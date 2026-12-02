"""Spool verified seconds, isolate the exact matrix engine and account for unprocessed coverage."""
import errno
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sealed_data import COUNTS, SEAL, guard
from study_features import REQUIRED, closed_bars


CLOCKS=("1s","5s","15s","30s")
FLAGS=("l1_missing","l2_missing","l3_missing","l4_missing","funding_missing","layer_missing")
RAW=("open","high","low","close","funding_settlement",*FLAGS)
SECOND=pd.Timedelta(seconds=1)
HORIZON=pd.Timedelta(hours=4)
# Enough workspace for the streamed DATA input and one bounded output member + TAR copy.
DISK_RESERVE=384*1024**2


class ResourceLimit(RuntimeError):
    pass


class PublicationError(Exception):
    """Canonical publication must abort if reception of a selected subpart fails."""


class NativeDeadline(RuntimeError):
    pass


def _last(value):
    return pd.Timestamp(value)


def _free(folder,required=0):
    available=shutil.disk_usage(folder).free
    if available<DISK_RESERVE+required:
        raise ResourceLimit(f"scratch bytes available={available}, required={required}, packaging reserve={DISK_RESERVE}")


def _wire(p,value):
    p.write_text(json.dumps(value,ensure_ascii=True,allow_nan=False),encoding="utf-8")


def _read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def _file_id(path,end):
    guard(end)
    with path.open("rb") as f:digest=hashlib.file_digest(f,"sha256").hexdigest()
    return {"file":str(path),"sha256":digest,"bytes":path.stat().st_size}


def _verified_table(item,end):
    path=Path(item["file"])
    if _file_id(path,end)!={k:item[k] for k in ("file","sha256","bytes")}:
        raise ValueError("Verified native scratch bytes changed")
    guard(end)
    return pd.read_parquet(path)


def _schema(frame):
    return tuple((str(c),str(d)) for c,d in frame.dtypes.items())


def _execution_columns(frame):
    return [c for c in frame if c in RAW or c.startswith("second_funding_")]


def _stream_frames(files,count,tf,same_schema):
    """Reassemble full execution OHLC and aggregate only complete clock buckets.

    On schema drift retain pandas' original concatenation/promotion semantics.
    """
    left=count;parts=[];thin=[];raw_parts=[];carry=None
    for item in files:
        if not left:break
        day=_verified_table(item,_last(item["last"])-pd.Timedelta(milliseconds=1)).iloc[:left]
        if day.empty:continue
        left-=len(day)
        if tf=="1s" or not same_schema:
            raw_parts.append(day)
            continue
        thin.append(day[_execution_columns(day)].copy())
        work=day if carry is None or carry.empty else pd.concat([carry,day])
        end=work.index[-1].floor(tf)
        ready=work.loc[:end];carry=work.loc[work.index>end].copy()
        if len(ready):parts.append(closed_bars(ready,tf,base_freq="1s"))
    if left:raise ValueError("Verified seconds prefix lost source rows")
    if raw_parts:
        raw=pd.concat(raw_parts) if len(raw_parts)>1 else raw_parts[0]
        raw_parts.clear()
        if tf=="1s" and raw[list(REQUIRED)].notna().all().all():
            # Verified UTC second index and complete OHLCV make the frozen
            # base-frequency mask an identity; the engine does not mutate bars.
            bars=raw
        else:
            bars=closed_bars(raw,tf,base_freq="1s")
        return raw[_execution_columns(raw)].copy(),bars
    raw=pd.concat(thin) if len(thin)>1 else thin[0]
    thin.clear()
    return raw,(pd.concat(parts) if parts else pd.DataFrame(index=raw.index[:0]))


def _memory_envelope():
    if not sys.platform.startswith("linux"):return {}
    import resource
    def fields(path):
        return {k:int(v.strip().split()[0])*1024 for k,_,v in
                (s.partition(":") for s in Path(path).read_text().splitlines()) if k in ("VmSize","MemAvailable")}
    available=fields("/proc/meminfo")["MemAvailable"]
    for limit,used in (("/sys/fs/cgroup/memory.max","/sys/fs/cgroup/memory.current"),
                       ("/sys/fs/cgroup/memory/memory.limit_in_bytes","/sys/fs/cgroup/memory/memory.usage_in_bytes")):
        if Path(limit).is_file() and Path(used).is_file():
            val=Path(limit).read_text().strip()
            if val.isdigit():
                statpath=Path(used).with_name("memory.stat")
                stats=dict(line.split() for line in statpath.read_text().splitlines()) if statpath.is_file() else {}
                reclaimable=int(stats.get("total_inactive_file",stats.get("inactive_file","0")))
                available=min(available,max(0,int(val)-int(Path(used).read_text())+reclaimable))
    baseline=fields("/proc/self/status")["VmSize"]
    reserve=min(384*1024**2,available//8)
    soft,hard=resource.getrlimit(resource.RLIMIT_AS)
    proposed=baseline+max(0,available-reserve)
    limit=min(v for v in (proposed,soft,hard) if v>=0)
    resource.setrlimit(resource.RLIMIT_AS,(limit,hard))
    return {"available_bytes":available,"process_baseline_vms":baseline,"address_limit_bytes":limit}


def _oom_kills():
    p=Path("/sys/fs/cgroup/memory.events")
    if p.is_file():
        return int(dict(line.split() for line in p.read_text().splitlines()).get("oom_kill","0"))
    return 0


def _worker_seconds():
    # The partition watchdog owns the hard deadline. Leave time to seal the
    # already-produced minute/seconds members and publish both control files.
    if not hasattr(signal,"getitimer"):return None
    remaining=signal.getitimer(signal.ITIMER_REAL)[0]
    return max(0.,remaining-150.) if remaining>0 else None


def _next_verified(iterator):
    remaining=_worker_seconds()
    if remaining is None:return next(iterator)
    if remaining<=0:raise NativeDeadline("registered partition closing before remaining native data could be checked")
    # One DATA download can retry beyond the cutoff. Interrupt only optional
    # source I/O, then restore the coordinator's original absolute deadline.
    deadline=time.monotonic()+signal.getitimer(signal.ITIMER_REAL)[0]
    original=signal.getsignal(signal.SIGALRM)
    def close(_signum,_frame):
        raise NativeDeadline("native source read reached the registered publication reserve")
    signal.signal(signal.SIGALRM,close)
    signal.setitimer(signal.ITIMER_REAL,remaining)
    try:return next(iterator)
    finally:
        signal.signal(signal.SIGALRM,original)
        signal.setitimer(signal.ITIMER_REAL,max(.001,deadline-time.monotonic()))


def _write_outputs(frame,kind,tf,part,folder,rows):
    import matrix
    # Bounded physical members keep an individual upload independent of a long run.
    nbytes=int(frame.memory_usage(index=True,deep=False).sum())
    chunks=max(1,(nbytes+96*1024**2-1)//(96*1024**2))
    for n,positions in enumerate(np.array_split(np.arange(len(frame)),chunks)):
        if not len(positions):continue
        piece=frame.iloc[positions[0]:positions[-1]+1]
        _free(folder,int(piece.memory_usage(index=True,deep=False).sum()))
        path=folder/f"part_{len(rows):06}.parquet"
        matrix.save(piece,path)
        rows.append({"kind":kind,"tf":tf,"part":part+(f"_r{n:04}" if chunks>1 else ""),
                     "file":path.name,"rows":len(piece)})


def _worker(specpath):
    import matrix
    spec=_read(specpath);folder=specpath.parent;resources={};started=time.monotonic()
    if sys.platform.startswith("linux") and spec.get("parent_pid"):
        import ctypes
        if ctypes.CDLL(None).prctl(1,signal.SIGKILL,0,0,0)!=0 or os.getppid()!=spec["parent_pid"]:
            raise RuntimeError("Parent orchestration is no longer active")
    status=folder/"status.json"
    def profile():
        resources["elapsed_seconds"]=round(time.monotonic()-started,3)
        if sys.platform.startswith("linux"):
            import resource
            resources["peak_rss_bytes"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        elif sys.platform=="win32":
            try:
                import psutil
                resources["peak_rss_bytes"]=psutil.Process().memory_info().peak_wset
            except (ImportError,AttributeError):pass
        return resources
    try:
        guard(_last(spec["last"])-pd.Timedelta(milliseconds=1))
        resources=_memory_envelope()
        ctx={}
        for key,item in spec["context"].items():
            obj=_verified_table(item,matrix.bound(spec["plan"]["year"]))
            ctx[key]=obj.iloc[:,0].rename(item["name"]) if item["series"] else obj
        tf=spec["tf"]
        raw,bars=_stream_frames(spec["files"],spec["rows"],tf,spec["same_schema"])
        if not len(raw) or raw.index[-1]!=_last(spec["last"]):raise ValueError("Worker source endpoint mismatch")
        # Train and transfer use exactly the same raw prefix. Constrain decisions
        # before transfer removes its resolution fields from study-visible rows.
        close=raw.index[-1]
        cells=[];matched=set();funding_diag={}
        def execute(interval):
            kwargs={"upload_frame":lambda f,k,t,p="":_write_outputs(f,k,t,p,folder,cells),
                    "matched":matched,"closed_bars":lambda *_args,**_kwargs:bars}
            if spec["plan"]["role"]=="training" and "second_funding_missing" in raw:
                from study_second_funding import barrier_labels_seconds
                def funded(times,tape,step):
                    lab=barrier_labels_seconds(times,tape,step=step)
                    funding_diag.update(ambiguous_primary_excluded=int(lab.attrs.get("funding_ambiguous_primary_excluded",0)),
                        primary_missing_rows=int(lab["second_funding_primary_missing"].sum()),
                        four_hour_missing_rows=int(lab["second_funding_4h_missing"].sum()))
                    return lab
                def join(ev,lab):
                    out=matrix.label_events(ev,lab)
                    if len(out):
                        out["second_funding_primary_missing"]=lab["second_funding_primary_missing"].reindex(out.timestamp).to_numpy(dtype="uint8")
                    return out
                kwargs.update(barrier_labels=funded,label_events=join)
            if spec["partial"]:
                y=spec["plan"]["year"]
                kwargs["end"]=min(pd.Timestamp(f"{y+1}-01-01",tz="UTC"),SEAL,close-HORIZON+pd.Timedelta(nanoseconds=1))
            interval(raw,"1s",(tf,),spec["part"],**kwargs)
        empty=raw.iloc[:0]
        matrix.publish(spec["plan"],prepared=(empty,ctx,empty),l3_worker=execute)
        _wire(status,{"status":"ok","outputs":cells,"matched":sorted(matched),"resources":profile(),
                      "funding_labels":funding_diag,"guard":dict(COUNTS)})
    except (MemoryError,ResourceLimit) as ex:
        _wire(status,{"status":"limit","reason":type(ex).__name__+": "+str(ex)[:240],"resources":profile(),"guard":dict(COUNTS)})
    except OSError as ex:
        kind="limit" if ex.errno in (errno.ENOMEM,errno.ENOSPC,errno.EFBIG) else "failed"
        _wire(status,{"status":kind,"reason":str(ex)[:240],"resources":profile(),"guard":dict(COUNTS)})
    except Exception as ex:
        _wire(status,{"status":"failed","reason":type(ex).__name__+": "+str(ex)[:240],
                      "resources":profile(),"guard":dict(COUNTS)})


def _launch(spec,folder):
    path=folder/"spec.json";_wire(path,dict(spec,parent_pid=os.getpid()))
    before=_oom_kills()
    remaining=_worker_seconds()
    if remaining==0:return {"status":"failed","reason":"registered partition closing; retained time for publication"}
    try:
        proc=subprocess.run([sys.executable,str(Path(__file__).resolve()),"--worker",str(path)],check=False,timeout=remaining)
    except subprocess.TimeoutExpired:
        return {"status":"failed","reason":"exact seconds computation exhausted the partition time available before publication"}
    status=folder/"status.json"
    if status.is_file():return _read(status)
    if proc.returncode==-getattr(signal,"SIGKILL",9) and _oom_kills()>before:
        return {"status":"limit","reason":"worker killed by recorded cgroup OOM"}
    return {"status":"failed","reason":f"isolated exact worker exited {proc.returncode} without an output receipt"}


def _context_files(ctx,folder,end):
    result={}
    for count,(key,obj) in enumerate(ctx.items()):
        guard(end)
        file=folder/f"context_{count}.parquet"
        series=isinstance(obj,pd.Series)
        frame=obj.to_frame() if series else obj
        _free(folder,int(frame.memory_usage(index=True,deep=False).sum()))
        frame.to_parquet(file,index=True,compression="zstd")
        result[key]=dict(_file_id(file,end),series=series,name=obj.name if series else None)
    return result


def _run_templates(files,total,stored,schema_ok,first,last,number,plan,context,temp,emit,launcher,budget,input_error=None):
    result={}
    # Coarse clocks may fit fully even when the annual 1s clock is impossible.
    for tf in reversed(CLOCKS):
        attempted=[]
        count=stored
        reason=input_error or "no storable verified prefix"
        if input_error:count=0
        while count:
            if budget["count"]>=5:
                reason="five resource-limit failures already observed for this annual partition"
                break
            partial=count<total
            lower=first+SECOND*(count-1)
            if partial and (not schema_ok or lower-first<HORIZON):
                reason="schema changes invalidate a prefix comparison" if not schema_ok else "no fully observable four-hour prefix"
                break
            part=f"_i{number:04}"+(f"_prefix{count}" if partial else "")
            spec=dict(files=files,rows=count,last=str(lower),tf=tf,plan=plan,
                      context=context,same_schema=schema_ok,partial=partial,part=part)
            with tempfile.TemporaryDirectory(prefix="trial-",dir=temp) as work:
                w=Path(work);out=launcher(spec,w)
                for k,v in out.get("guard",{}).items():
                    if k in COUNTS:COUNTS[k]+=int(v)
                if COUNTS["guard_blocked"]:raise ValueError("Isolated native worker blocked an unsealed input")
                attempted.append({k:v for k,v in out.items() if k not in ("outputs","matched")}|{"rows":count})
                if out["status"]=="ok":
                    try:
                        for item in out["outputs"]:emit(w/item["file"],item)
                    except Exception as exc:
                        raise PublicationError("Selected immutable output reception failed") from exc
                    result[tf]={"status":"PARTIAL_RESOURCE_LIMIT" if partial else "COMPLETE",
                        "verified_seconds":total,"processed_seconds":count,"first_utc":str(first),"last_utc":str(last),
                        "processed_last_utc":str(lower),"latest_eligible_decision_utc":str(lower-HORIZON) if partial else None,
                        "output_rows":{k:sum(item["rows"] for item in out["outputs"] if item["kind"]==k)
                                       for k in ("features","events","labels")},
                        "reason":"bounded disk prefix or full attempt reached resource limit" if partial else None,
                        "attempts":attempted}
                    break
                reason=out["reason"]
                if out["status"]!="limit":break
                budget["count"]+=1
            count//=2
        if tf not in result:
            result[tf]={"status":"FAILED","verified_seconds":total,"processed_seconds":0,"first_utc":str(first),
                        "last_utc":str(last),"reason":reason,
                        "attempts":attempted}
    return result


def empty_coverage(status,reason):
    return {"status":status,"first_utc":None,"last_utc":None,"verified_seconds":0,
            "verified_utc_day_count":0,"coverage_basis":"verified native source intervals",
            "reason":reason,"runs":[],"clocks":{tf:{"status":status,"processed_seconds":0,
            "verified_seconds":0,"first_utc":None,"last_utc":None,"reason":reason} for tf in CLOCKS}}


def seconds_coverage(blocks,plan,context,emit,*,launcher=_launch):
    """Consume only verified native days. No worker uploads directly."""
    import matrix
    summary=empty_coverage("NO_VERIFIED_L3","no verified native L3 seconds")
    budget={"count":0};input_error=None;source_failed=False;days=set()
    with tempfile.TemporaryDirectory(prefix="l3-study-") as root:
        temp=Path(root);ctx=None;files=[];total=stored=0
        schema=None;same_schema=True;first=last=None;spool_error=None
        def finish():
            if not total:return
            clocks=_run_templates(files,total,stored,same_schema,first,last,len(summary["runs"]),plan,ctx,temp,emit,launcher,budget,input_error)
            summary["runs"].append({"first_utc":str(first),"last_utc":str(last),"verified_seconds":total,
                                    "spooled_seconds":stored,"spool_limit":spool_error,"clocks":clocks})
            for f in files:Path(f["file"]).unlink()
        iterator=iter(blocks)
        while True:
            if _worker_seconds()==0:
                input_error="registered partition closing before the remaining native DATA could be checked"
                break
            try:day=_next_verified(iterator)
            except StopIteration:break
            except Exception as exc:
                if COUNTS["guard_blocked"]:raise
                input_error=f"verified-source read stopped: {type(exc).__name__}: {exc}"[:360]
                source_failed=not isinstance(exc,NativeDeadline)
                break
            if day.empty:continue
            if (str(day.index.tz)!="UTC" or day.index[0]!=day.index[0].floor("s") or
                not day.index.is_monotonic_increasing or day.index.has_duplicates or
                (day.index.to_series().diff().iloc[1:]!=SECOND).any()):
                input_error="Malformed verified seconds block";source_failed=True;break
            guard(day.index[-1]-pd.Timedelta(milliseconds=1))
            first_day=(day.index[0]-pd.Timedelta(nanoseconds=1)).normalize()
            last_day=(day.index[-1]-pd.Timedelta(nanoseconds=1)).normalize()
            days.update(str(d.date()) for d in pd.date_range(first_day,last_day,freq="D"))
            if last is not None and day.index[0]<=last:
                input_error="Overlapping verified native seconds";source_failed=True;break
            if last is not None and day.index[0]!=last+SECOND:
                finish();files=[];total=stored=0;schema=None;same_schema=True;first=None;spool_error=None
            if ctx is None:ctx=_context_files(context,temp,matrix.bound(plan["year"]))
            if first is None:first=day.index[0]
            last=day.index[-1]
            total+=len(day)
            if schema is None:schema=_schema(day)
            same_schema=same_schema and schema==_schema(day)
            if spool_error:continue
            file=temp/f"day_{len(files):05}.parquet"
            try:
                _free(temp,int(day.memory_usage(index=True,deep=False).sum()))
                day.to_parquet(file,index=True,compression="zstd")
                files.append(dict(_file_id(file,last-pd.Timedelta(milliseconds=1)),last=str(last)))
                stored+=len(day)
            except (ResourceLimit,OSError) as exc:
                if isinstance(exc,OSError) and exc.errno not in (errno.ENOSPC,errno.EFBIG):raise
                file.unlink(missing_ok=True);spool_error=str(exc)[:240]
        finish()
    runs=summary["runs"]
    if runs:
        summary.update(first_utc=runs[0]["first_utc"],last_utc=runs[-1]["last_utc"],
                       verified_seconds=sum(r["verified_seconds"] for r in runs))
        summary["unverified_seconds_between_first_and_last"]=int(
            (_last(summary["last_utc"])-_last(summary["first_utc"]))/SECOND)+1-summary["verified_seconds"]
        for tf in CLOCKS:
            rr=[r["clocks"][tf] for r in runs]
            ok=sum(r["processed_seconds"] for r in rr)
            states={r["status"] for r in rr}
            status="COMPLETE" if states=={"COMPLETE"} else ("PARTIAL_RESOURCE_LIMIT" if "FAILED" not in states else "FAILED")
            summary["clocks"][tf]={"status":status,"processed_seconds":ok,"verified_seconds":summary["verified_seconds"],
                                   "skipped_verified_seconds":summary["verified_seconds"]-ok,
                                   "first_utc":summary["first_utc"],"last_utc":summary["last_utc"],
                                   "first_processed_utc":next((r["first_utc"] for r in rr if r["processed_seconds"]),None),
                                   "last_processed_utc":next((r["processed_last_utc"] for r in reversed(rr) if r["processed_seconds"]),None),
                                   "reason":next((r["reason"] for r in rr if r["reason"]),None)}
        states={v["status"] for v in summary["clocks"].values()}
        summary["status"]="COMPLETE" if states=={"COMPLETE"} else ("PARTIAL_RESOURCE_LIMIT" if "FAILED" not in states else "FAILED")
        summary["reason"]=next((r["reason"] for r in summary["clocks"].values() if r["reason"]),None)
    if input_error:
        if not runs:summary=empty_coverage("FAILED",input_error)
        else:summary.update(status="FAILED",reason=input_error)
        summary["source_failed"]=source_failed
    summary["resource_limit_failures"]=budget["count"]
    summary["verified_utc_day_count"]=len(days)
    return summary


def _smoke():
    """Compare every stored scientific field to one uninterrupted frozen calculation."""
    import matrix
    from unittest.mock import patch
    n=34719;rng=np.random.default_rng(20261202)
    idx=pd.date_range("2020-03-31T20:45:01Z",periods=n,freq="s",name="timestamp")
    t=np.arange(n)
    price=100+1.91*np.sin(t*.004)+.38*np.sin(t*.015)+rng.normal(0,.001,n)
    op=np.r_[price[0],price[:-1]];vol=rng.uniform(1,7,n)
    raw=pd.DataFrame({"open":op,"high":np.maximum(op,price)+.007,"low":np.minimum(op,price)-.007,
        "close":price,"volume":vol,"quote_volume":vol*price,"taker_buy_volume":vol*.65,"trades":rng.integers(1,8,n),
        "funding_settlement":np.where(t%7200==31,.0001,0),"l1_missing":np.uint8(0),"l3_missing":np.uint8(0),
        "l4_missing":np.uint8(1),"layer_missing":np.uint8(1),
        "large_trade_buy_notional":np.where(t%11==0,vol*price,0.)},index=idx)
    raw.loc[raw.index[30:44],"large_trade_buy_notional"]=np.nan
    plan=dict(symbol="SYNTHUSDT",year=2020,years=[2020],version="v2",role="training",markers={"L3":{"status":"OK"}},
              ranks_complete=True,feature_commit="a"*40)
    ctx={"btc":raw.close.iloc[::60].rename("btc"),"eth":raw.close.iloc[::60].rename("eth")*.99}
    blocks=[raw.iloc[:8381],raw.iloc[8381:19776],raw.iloc[19776:]]
    exact={};selected={};forced=0
    import io
    def published_frame(f):
        body=io.BytesIO();matrix.save(f,body);body.seek(0)
        return pd.read_parquet(body)
    def reference(interval):
        def capture(f,k,tf,_part=""):
            exact[k,tf]=published_frame(f)
        interval(raw,"1s",CLOCKS,upload_frame=capture,matched=set())
    with tempfile.TemporaryDirectory() as work,patch.object(matrix,"CACHE",Path(work)):
        e=raw.iloc[:0];matrix.publish(plan,prepared=(e,ctx,e),l3_worker=reference)
        def receive(p,item):
            key=item["kind"],item["tf"]
            f=pd.read_parquet(p)
            selected[key]=pd.concat([selected[key],f]) if key in selected else f
        full_seconds={};transfer_seconds={};partial_transfer={}
        def limited(spec,folder):
            nonlocal forced
            if spec["tf"]=="1s" and spec["rows"]==n:
                forced+=1
                with tempfile.TemporaryDirectory(dir=folder) as full:
                    out=_launch(spec,Path(full))
                    assert out["status"]=="ok",out
                    for item in out["outputs"]:
                        full_seconds[item["kind"]]=pd.read_parquet(Path(full)/item["file"])
                return {"status":"limit","reason":"synthetic observed ENOMEM for full 1s"}
            if spec["tf"]=="30s":
                with tempfile.TemporaryDirectory(dir=folder) as part:
                    transfer=dict(spec,rows=n//2,last=str(idx[n//2-1]),partial=True,plan=dict(plan,role="transfer"))
                    out=_launch(transfer,Path(part))
                    assert out["status"]=="ok",out
                    for item in out["outputs"]:transfer_seconds[item["kind"]]=pd.read_parquet(Path(part)/item["file"])
            return _launch(spec,folder)
        reports=seconds_coverage(blocks,plan,ctx,receive,launcher=limited)
        assert reports["status"]=="PARTIAL_RESOURCE_LIMIT" and forced==1 and reports["resource_limit_failures"]==1,reports
        cutoff=idx[n//2-1]
        cells=0
        for kind,actual in full_seconds.items():
            pd.testing.assert_frame_equal(actual,exact[kind,"1s"],check_exact=True,check_freq=False)
            cells+=actual.size
        def ref_transfer(interval):
            def capture(f,k,tf,part=""):partial_transfer[k]=published_frame(f)
            interval(raw.iloc[:n//2],"1s",("30s",),upload_frame=capture,matched=set(),end=cutoff-HORIZON+pd.Timedelta(nanoseconds=1))
        matrix.publish(dict(plan,role="transfer"),prepared=(e,ctx,e),l3_worker=ref_transfer)
        assert set(transfer_seconds)==set(partial_transfer)=={"events","features"}
        for kind,actual in transfer_seconds.items():
            pd.testing.assert_frame_equal(actual,partial_transfer[kind],check_exact=True,check_freq=False)
            cells+=actual.size
        assert (transfer_seconds["events"].timestamp+HORIZON<=cutoff).all()
        for tf in CLOCKS:
            for kind in ("events","features","labels"):
                base=exact[kind,tf];actual=selected[kind,tf]
                if tf=="1s":
                    if kind=="events":
                        base=base[(base.label_end<=cutoff)&(base.resolution<=cutoff)].reset_index(drop=True)
                        actual=actual.reset_index(drop=True)
                        assert len(actual)>0 and (actual.timestamp+HORIZON<=cutoff).all()
                    else:
                        assert actual.index.is_unique and actual.index.isin(base.index).all()
                        base=base.loc[actual.index]
                pd.testing.assert_frame_equal(actual,base,check_exact=True,check_freq=False)
                cells+=actual.size
        assert reports["verified_seconds"]==n and len(reports["runs"])==1
        assert all(reports["clocks"][tf]["status"]=="COMPLETE" for tf in CLOCKS if tf!="1s")
        # A true gap starts a fresh segment. A midnight / unaligned input file boundary does not.
        check=[]
        def tiny(spec,folder):
            check.append((spec["tf"],spec["rows"]))
            return {"status":"ok","outputs":[],"matched":[]}
        g=seconds_coverage([raw.iloc[:100],raw.iloc[140:250]],plan,{},lambda *a:None,launcher=tiny)
        assert len(g["runs"])==2 and len(check)==8 and g["verified_seconds"]==210
        bad=seconds_coverage([raw.iloc[:100],raw.iloc[98:140]],plan,{},lambda *a:None,launcher=tiny)
        assert bad["status"]=="FAILED"
        denied=[]
        def pressure(spec,folder):
            denied.append(spec["tf"])
            return {"status":"limit","reason":"synthetic observed allocator limit"}
        exhausted=seconds_coverage(blocks,plan,{},lambda *a:None,launcher=pressure)
        assert exhausted["status"]=="FAILED" and exhausted["resource_limit_failures"]==len(denied)==5
    funds=exact["labels","1s"].filter(like="_funding_bp")
    print(json.dumps({"synthetic":True,"verified_seconds":n,"compared_cells":cells,"compared_all_scientific_fields":True,
        "genuine_gap_runs":2,"crossed_utc_midnight":True,"complete_clocks":3,"partial_clocks":1,
        "fully_resolved_prefix_events":len(selected["events","1s"]),"failed_attempts":1,
        "full_1s_also_equal":True,"withheld_transfer_prefix_events":len(transfer_seconds["events"]),
        "nonzero_signed_native_carry_cells":int((funds.fillna(0)!=0).sum().sum()),"crossed_utc_month":True,
        "workers":{tf:item["attempts"][-1].get("resources") for tf,item in reports["runs"][0]["clocks"].items()}}),flush=True)


def _minute_smoke():
    import matrix
    import study_l3_runs as l3
    import study_layers
    from study_fast import _fixture
    from contextlib import ExitStack
    from unittest.mock import patch
    raw,_=_fixture(1200,"1m");year=raw.index[0].year
    sy="SYNTHUSDT"
    plan=dict(symbol=sy,year=year,years=[year],version="v2",role="training",markers={"L3":{"status":"OK"}},
              ranks_complete=False,feature_commit="a"*40,peers=[])
    observed={}
    for mode in ("PARTIAL_RESOURCE_LIMIT","FAILED","SOURCE_INTEGRITY"):
        writes=[]
        with tempfile.TemporaryDirectory() as work,ExitStack() as stack:
            folder=Path(work)
            stack.enter_context(patch.object(matrix,"CACHE",folder))
            stack.enter_context(patch.object(matrix,"inputs",return_value=raw))
            stack.enter_context(patch.object(matrix,"USE_FRAMES",("1m",)))
            stack.enter_context(patch.object(matrix,"put",side_effect=lambda tag,files:writes.extend(p.name for p in files)))
            stack.enter_context(patch.object(study_layers,"enrich_minutes",side_effect=lambda m,s,y,b:b))
            stack.enter_context(patch.object(study_layers,"load_layers",return_value=iter(())))
            def probe(blocks,p,ctx,emit):
                assert any(f.endswith(".tar") for f in writes),"minutes were not flushed before native seconds"
                if mode in ("PARTIAL_RESOURCE_LIMIT","SOURCE_INTEGRITY"):
                    f=pd.DataFrame({"timestamp":raw.index[:1]})
                    path=folder/"synthetic.parquet";matrix.save(f,path)
                    emit(path,{"tf":"1s","kind":"events","part":"_fixture","rows":1})
                state="FAILED" if mode=="SOURCE_INTEGRITY" else mode
                return {"status":state,"clocks":{"1s":{"status":state}},"reason":"synthetic",
                        "source_failed":mode=="SOURCE_INTEGRITY"}
            stack.enter_context(patch.object(l3,"seconds_coverage",side_effect=probe))
            matrix.publish(plan)
            manifest=f"manifest_{sy}_v2_{year}.csv";receipt=f"guards_{sy}_v2_{year}.json"
            assert writes[-2:]==[receipt,manifest]
            f=pd.read_csv(folder/"out"/manifest);g=_read(folder/"out"/receipt)
            assert g["seconds_coverage"]["status"]==("FAILED" if mode=="SOURCE_INTEGRITY" else mode)
            minute=f[f.timeframe=="1m"]
            assert {"features","events","labels"}<=set(minute.kind)
            if mode=="PARTIAL_RESOURCE_LIMIT":assert list(f.loc[f.timeframe=="1s","seconds_coverage_status"])==[mode]
            if mode=="SOURCE_INTEGRITY":assert not (f.timeframe=="1s").any()
            observed[mode]=int(minute.loc[minute.kind=="events","rows"].sum())
    print(json.dumps({"synthetic":True,"no_v1_source":True,"verified_minute_events":observed,"canonical_manifest_last":True}))


def _funding_smoke():
    """Signed tape -> real isolated native engine -> priced label and missing flag."""
    import matrix
    from study_second_funding import barrier_labels_seconds
    n=21_809
    idx=pd.date_range("2020-02-28T22:00:01Z",periods=n,freq="s",name="timestamp")
    t=np.arange(n);cl=100+1.6*np.sin(t*.004)+.64*np.sin(t*.02)
    payment=t%30==0
    entry=np.flatnonzero(payment & (t>0))
    cl[entry]=cl[entry-1]
    op=np.r_[cl[0],cl[:-1]]
    spread=np.where(payment,0.,.001)
    frame=pd.DataFrame({"open":op,"high":np.maximum(cl,op)+spread,"low":np.minimum(cl,op)-spread,
        "close":cl,"volume":2.+t%7,"funding_settlement":np.where(payment,np.where((t//30)%2,.0002,-.00015),0.),
        "second_funding_missing":((t>=1200)&(t<2200)).astype("uint8"),
        "second_funding_count":payment.astype("int32"),"second_funding_nonzero":payment.astype("uint8")},index=idx)
    plan=dict(symbol="SYNTHUSDT",year=2020,years=[2020],version="v2",role="training",markers={"L3":{"status":"OK"}},
              ranks_complete=False,feature_commit="a"*40,peers=[])
    with tempfile.TemporaryDirectory() as work:
        root=Path(work);inputs=[]
        for i,chunk in enumerate((frame.iloc[:817],frame.iloc[817:])):
            path=root/f"raw_{i}.parquet";matrix.save(chunk,path)
            inputs.append(dict(_file_id(path,chunk.index[-1]),last=str(chunk.index[-1])))
        spec=dict(files=inputs,rows=n,last=str(idx[-1]),tf="30s",plan=plan,context={},
                  same_schema=True,partial=False,part="_funding_test")
        out=_launch(spec,root)
        assert out["status"]=="ok",out
        tables={r["kind"]:pd.read_parquet(root/r["file"]) for r in out["outputs"]}
        labels=tables["labels"];events=tables["events"]
        direct=barrier_labels_seconds(labels.index,frame,step=1)
        pd.testing.assert_frame_equal(labels,direct,check_exact=True,check_freq=False)
        expected=labels.second_funding_primary_missing.reindex(events.timestamp).to_numpy(dtype="uint8")
        np.testing.assert_array_equal(events.second_funding_primary_missing,expected)
        assert len(labels) and len(events) and int(labels.second_funding_4h_missing.sum())>0
        assert not events.net_bp.isna().any()
        carry=labels.filter(like="_funding_bp")
        nonzero=int((carry.fillna(0)!=0).sum().sum())
        assert nonzero>0
        print(json.dumps({"synthetic":True,"signed_label_rows":len(labels),"label_cells":labels.size,
            "event_rows":len(events),"nonzero_signed_carry_cells":nonzero,"worker_funding":out["funding_labels"]}),flush=True)


def _guard_smoke():
    # The deliberately invalid timestamp is control metadata only. There is
    # no market file for this test and the worker must return before any read.
    with tempfile.TemporaryDirectory() as work:
        root=Path(work)
        refused=_launch({"last":str(SEAL+pd.Timedelta(milliseconds=2))},root)
        assert refused["status"]=="failed" and refused["guard"]["guard_blocked"]==1,refused
        previous=dict(COUNTS)
        stamp=pd.Timestamp("2020-01-01",tz="UTC")
        try:
            _run_templates([],1,1,True,stamp,stamp,0,{"year":2020},{},root,lambda *a:None,
                           lambda spec,folder:refused,{"count":0})
        except ValueError:
            assert COUNTS["guard_blocked"]==previous["guard_blocked"]+1
        else:raise AssertionError("child seal rejection did not abort publication")
        finally:COUNTS.update(previous)
        p=root/"synthetic.parquet";p.write_bytes(b"synthetic A")
        original=_file_id(p,stamp);p.write_bytes(b"synthetic B")
        try:_verified_table(original,stamp)
        except ValueError as ex:assert "scratch bytes changed" in str(ex)
        else:raise AssertionError("changed spool reached the parquet reader")
    print(json.dumps({"synthetic":True,"child_guard_blocked":1,"parent_abort":True,
                      "mutated_scratch_rejected_before_decode":True,"actual_postseal_reads":0}))


if __name__=="__main__":
    if sys.argv[1:2]==["--worker"]:_worker(Path(sys.argv[2]))
    elif sys.argv[1:]==["--smoke"]:_smoke()
    elif sys.argv[1:]==["--minute-smoke"]:_minute_smoke()
    elif sys.argv[1:]==["--funding-smoke"]:_funding_smoke()
    elif sys.argv[1:]==["--guard-smoke"]:_guard_smoke()
