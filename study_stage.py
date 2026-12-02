"""Prepare an immutable pre-freeze v2 minute matrix; only promote a verified identical final plan."""
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import tarfile
import tempfile
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pandas as pd
import pyarrow as pa
import requests

import matrix
from ingest import gh, put
from sealed_data import COUNTS, SEAL, guard
from study_layers import LAYER_GAPS, enrich_minutes, peer_context


TAG="study-v2-stage"
CUTOFF=datetime(2026,12,2,19,tzinfo=timezone.utc)
CAP=1_900_000_000
MODULES=("matrix","study_stage","study_layer_overlay","study_features","study_fast","study_events",
         "study_fast_paths","study_layers","study_costs","score_job","ingest","sealed_data")


def _json(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def _digest(path,end):
    guard(end)
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def _hex(value,n):
    return isinstance(value,str) and re.fullmatch(r"[a-f0-9]{"+str(n)+"}",value) is not None


def _identity(p):
    sy=p["symbol"]; y=p["year"]
    if (p["version"]!="v2" or p["role"] not in ("training","transfer")
        or not re.fullmatch(r"[A-Z0-9]+USDT",sy) or not isinstance(y,int) or not 2019<=y<=2025
        or not _hex(p["stage_slot"],20) or y not in p["years"]
        or any(type(v) is not int or not 2019<=v<=2025 for v in p["years"])):
        raise ValueError("Invalid minute stage coordinates")
    return sy,y,matrix.bound(y)


def _eligible(p):
    markers=p.get("markers",{})
    return (markers.get("L3",{}).get("status")!="OK" and
            any(markers.get(k,{}).get("status")=="OK" for k in ("L1","L2","L4")) and
            _hex(p.get("v1_source",{}).get("manifest_sha256"),64))


def _frozen(p,now):
    why=p.get("stage_freeze_authority")
    if why=="cutoff" and now>=CUTOFF:return
    if why=="all_terminal" and all(p.get("markers",{}).get(k,{}).get("status") in
                                    ("OK","FAILED","UNAVAILABLE") for k in ("L1","L2","L3","L4")):return
    raise ValueError("Official publication requires the scheduled cutoff or four terminal markers")


def _pointer(p):
    return f"stage_pointer_{p['symbol']}_{p['year']}_{p['stage_slot']}.json"


def _signature(frame):
    # Chunked Arrow IPC binds actual values, timestamps, order and dtypes.
    h=hashlib.sha256()
    for i in range(0,max(1,len(frame)),32768):
        if isinstance(frame,pd.Series):frame=frame.to_frame()
        table=pa.Table.from_pandas(frame.iloc[i:i+32768],preserve_index=True)
        sink=pa.BufferOutputStream()
        with pa.ipc.new_stream(sink,table.schema) as writer:writer.write_table(table)
        buf=sink.getvalue()
        h.update(len(buf).to_bytes(8,"big"));h.update(buf)
    return h.hexdigest()


def _snapshot(p):
    from score_job import _source_rows
    sy,y,end=_identity(p)
    guard(end)
    if COUNTS["guard_blocked"] or LAYER_GAPS:raise ValueError("Unclean computation diagnostics")
    _source_rows(sy,y,p["v1_source"]["manifest_sha256"])
    base=matrix.inputs(p)
    ctx=peer_context(sy,y,p.get("peers",[]),matrix.minute_reader)
    if not p.get("ranks_complete"):
        ctx={k:v for k,v in ctx.items() if not k.startswith("rank_") and k!="market_up_share"}
    enriched=enrich_minutes(p["markers"],sy,y,base)
    if LAYER_GAPS or COUNTS["guard_blocked"]:raise ValueError("Incomplete signed inputs")
    sources={}; names={(sy,yr) for yr in p["years"]}
    if p.get("peers"):
        names.update((s,yr) for s in set(p["peers"]+[sy,"BTCUSDT","ETHUSDT"]) for yr in (y-1,y))
    for symbol,yr in sorted(names):
        if not re.fullmatch(r"[A-Z0-9]+USDT",symbol):raise ValueError("Invalid peer")
        name=f"minutes_{symbol}_{yr}.parquet"; path=matrix.CACHE/"minute"/name
        sources[name]=_digest(path,matrix.bound(yr)) if path.exists() else None
    funding=p["funding_tag"]
    if not re.fullmatch(r"[A-Za-z0-9_-]+",funding):raise ValueError("Invalid funding tag")
    rest=matrix.CACHE/funding/"funding_20251101_14.csv"
    sources["funding_rest"]=_digest(rest,SEAL) if rest.exists() else None
    runtime={"python":platform.python_version(),"machine":platform.machine(),"system":platform.system()}
    cpuinfo=Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        cpu={}
        for line in cpuinfo.read_text(encoding="utf-8").split("\n\n")[0].splitlines():
            k,sep,v=line.partition(":")
            if sep and k.strip() in ("vendor_id","cpu family","model","stepping","flags","Features"):
                cpu[k.strip()]=v.strip()
        runtime["cpu"]=cpu
    runtime["dispatch"]={k:os.environ.get(k) for k in ("NUMBA_CPU_NAME","NUMBA_CPU_FEATURES",
            "NPY_DISABLE_CPU_FEATURES","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")}
    for pkg in ("pandas","numpy","pyarrow","scipy","numba","llvmlite","bottleneck","numexpr"):
        try:runtime[pkg]=version(pkg)
        except PackageNotFoundError:runtime[pkg]=None
    code={m:_digest(Path(__file__).with_name(m+".py"),end) for m in MODULES}
    commit=os.environ.get("GITHUB_SHA","")
    if not _hex(commit,40):raise ValueError("Missing immutable execution revision")
    plan={k:v for k,v in p.items() if k not in ("stage_slot","stage_freeze_authority","stage_pointer_digest","mode")}
    receipt={"plan":plan,"seal":str(SEAL),"code":code,"commit":commit,"runtime":runtime,
             "minute_files":sources,"actual_bars_and_settlements":_signature(base),
             "actual_enrichment":_signature(enriched),
             "actual_context":{k:_signature(v) for k,v in sorted(ctx.items())}}
    return hashlib.sha256(_json(receipt)).hexdigest(),(base,ctx,enriched)


class Store:
    """Release metadata and bounded streaming reads. All write operations are immutable."""

    def __init__(self,end):
        self.end=end
        self.inventory={}

    def assets(self,tag,refresh=False):
        guard(self.end)
        if tag not in self.inventory or refresh:
            data=json.loads(gh("release","view",tag,"--json","assets"))
            self.inventory[tag]={a["name"]:a for a in data["assets"]}
        return self.inventory[tag]

    def meta(self,tag,name,refresh=False):
        a=self.assets(tag,refresh).get(name)
        if a is None:return None
        d=a.get("digest","")
        if not isinstance(d,str) or not d.startswith("sha256:") or not _hex(d[7:],64):
            raise ValueError("Release asset lacks SHA-256")
        size=a.get("size")
        if type(size) is not int or not 0<size<=CAP:raise ValueError("Asset length out of bounds")
        return {"sha256":d[7:],"bytes":size}

    def read(self,tag,name,dest,expected,limit=CAP):
        if self.meta(tag,name)!=expected or expected["bytes"]>limit:raise ValueError("Release inventory mismatch")
        guard(self.end)
        if shutil.disk_usage(dest.parent).free<expected["bytes"]+128*1024**2:raise OSError("Insufficient bounded workspace")
        with requests.get(matrix.URL+tag+"/"+name,stream=True,timeout=(15,120)) as response:
            response.raise_for_status()
            h=hashlib.sha256(); size=0
            with dest.open("wb") as file:
                for block in response.iter_content(2**20):
                    size+=len(block)
                    if size>expected["bytes"]:raise ValueError("Stream exceeds declared size")
                    h.update(block);file.write(block)
        if size!=expected["bytes"] or h.hexdigest()!=expected["sha256"]:raise ValueError("Corrupt release stream")

    def write(self,tag,path):
        expected={"sha256":_digest(path,self.end),"bytes":path.stat().st_size}
        old=self.meta(tag,path.name,True)
        if old is not None and old!=expected:raise ValueError("Immutable release name conflict: "+path.name)
        if old is None:
            try:put(tag,[path])
            except Exception:
                if self.meta(tag,path.name,True)!=expected:raise
        if self.meta(tag,path.name,True)!=expected:raise ValueError("Release upload readback mismatch")
        return expected


class Publication:
    tag=TAG

    def __init__(self,p,fp,store,folder):
        self.p=p;self.fp=fp;self.store=store;self.folder=folder
        self.prefix=f"stage_{fp}_";self.refs={}

    def put(self,tag,paths):
        if tag!=TAG:raise ValueError("Stage destination mismatch")
        for path in paths:
            if path.name.startswith(self.prefix) and path.suffix==".tar":
                self.store.write(TAG,path);continue
            if path.name not in (f"guards_{self.p['symbol']}_v2_{self.p['year']}.json",
                                 f"manifest_{self.p['symbol']}_v2_{self.p['year']}.csv"):
                raise ValueError("Unexpected stage metadata")
            copy=self.folder/(self.prefix+path.name)
            shutil.copyfile(path,copy)
            self.refs[path.suffix]=dict(name=copy.name,**self.store.write(TAG,copy))


def _runner():
    if os.environ.get("GITHUB_ACTIONS")!="true":raise RuntimeError("Stage work requires an Actions runner")


def prepare(p):
    _runner()
    sy,y,end=_identity(p)
    if not _eligible(p):return False
    fp,prepared=_snapshot(p)
    store=Store(end)
    with tempfile.TemporaryDirectory(prefix="stage-publish-") as work:
        folder=Path(work);pub=Publication(p,fp,store,folder)
        matrix.publish(p,prepared=prepared,publication=pub)
        if COUNTS["guard_blocked"] or LAYER_GAPS:raise ValueError("Incomplete stage computation")
        index=pub.refs[".csv"];guards=pub.refs[".json"]
        guard(end);df=pd.read_csv(folder/index["name"])
        if df.empty:raise ValueError("Empty stage matrix")
        pointer={"format":1,"symbol":sy,"year":y,"slot":p["stage_slot"],"fingerprint":fp,
                 "manifest":index,"manifest_url":matrix.URL+TAG+"/"+index["name"],
                 "guards":guards,"members":len(df),"bundles":df.asset_url.nunique()}
        path=folder/_pointer(p);path.write_bytes(_json(pointer))
        store.write(TAG,path)
    return True


def _check_archive(path,rows,exclusive,end):
    """Verify TAR structure, actual member extents, lengths and emitted file bytes."""
    guard(end)
    needed={r.member:r for r in rows.itertuples(index=False)}
    if len(needed)!=len(rows):raise ValueError("Duplicate members in stage reference")
    seen=set()
    with tarfile.open(path,"r:") as archive:
        for info in archive:
            if not info.isfile() or not re.fullmatch(r"[A-Za-z0-9_\-.]+\.parquet",info.name):
                raise ValueError("Unexpected TAR member")
            r=needed.get(info.name)
            if r is None:
                if exclusive:raise ValueError("Unmanifested staged member")
                continue
            if (info.name in seen or info.offset_data!=int(r.byte_offset) or info.size!=int(r.byte_length)
                or info.offset_data+info.size>path.stat().st_size):
                raise ValueError("Invalid TAR member extent")
            guard(end)
            with archive.extractfile(info) as file:digest=hashlib.file_digest(file,"sha256").hexdigest()
            if digest!=r.sha256:raise ValueError("TAR member SHA-256 mismatch")
            seen.add(info.name)
    if seen!=set(needed):raise ValueError("Missing referenced TAR members")


def _read_ref(store,fp,ref,basename,folder,limit):
    name="stage_"+fp+"_"+basename
    if ref.get("name")!=name:raise ValueError("Stage reference name mismatch")
    path=folder/name
    store.read(TAG,name,path,{"sha256":ref["sha256"],"bytes":ref["bytes"]},limit)
    return path


def _promote(p,fp,store,folder):
    from score_job import validate_member_lineage
    sy,y,end=_identity(p);tag=f"events-v2-{sy}"; pointer_name=_pointer(p)
    expected=store.meta(TAG,pointer_name)
    if expected is None:return False
    pc_pin=p.get("stage_pointer_digest")
    if pc_pin and pc_pin!="sha256:"+expected["sha256"]:raise ValueError("PC pointer pin differs")
    path=folder/pointer_name
    store.read(TAG,pointer_name,path,expected,64*1024)
    guard(end);ptr=json.loads(path.read_bytes())
    if (ptr["format"],ptr["symbol"],ptr["year"],ptr["slot"],ptr["fingerprint"])!=(1,sy,y,p["stage_slot"],fp):
        return False
    index_name=f"manifest_{sy}_v2_{y}.csv";guard_name=f"guards_{sy}_v2_{y}.json"
    ip=_read_ref(store,fp,ptr["manifest"],index_name,folder,16*1024**2)
    if ptr["manifest_url"]!=matrix.URL+TAG+"/"+ip.name:raise ValueError("Unapproved stage index URL")
    gp=_read_ref(store,fp,ptr["guards"],guard_name,folder,32*1024**2)
    guard(end);receipt=json.loads(gp.read_bytes());df=pd.read_csv(ip)
    if (receipt.get("symbol")!=sy or receipt.get("year")!=y or receipt.get("version")!="v2" or
        receipt.get("guard_blocked")!=0 or receipt.get("optional_layer_gaps")!=[] or
        receipt.get("minute_overlay",{}).get("source_manifest_sha256")!=p["v1_source"]["manifest_sha256"]):
        raise ValueError("Unexpected stage guard receipt")
    if (df.empty or len(df)!=ptr["members"] or df.member.duplicated().any()
        or df.asset_url.nunique()!=ptr["bundles"] or set(df.symbol)!={sy} or set(df.year)!={y}
        or set(df.role)!={p["role"]} or set(df.version)!={"v2"} or not set(df.timeframe)<=set(matrix.USE_FRAMES)
        or not set(df.kind)<={"events","features","labels","native"}
        or not (df.rows>0).all()):raise ValueError("Unexpected stage manifest declarations")
    stage_prefix=matrix.URL+TAG+"/"
    old_prefix=matrix.URL+f"events-v1-{sy}/"
    native=df.asset_url.str.startswith(stage_prefix)
    if not native.any():raise ValueError("Empty stage edition")
    if not df.loc[~native,"asset_url"].str.startswith(old_prefix).all():raise ValueError("Unapproved stage source")
    groups=[]
    result=df.copy()
    for source,rows in df.groupby("asset_url",sort=True):
        is_stage=source.startswith(stage_prefix);name=source.rsplit("/",1)[1]
        if not re.fullmatch(r"[A-Za-z0-9_.-]+\.tar",name) or ".." in name:
            raise ValueError("Unapproved bundle name")
        if is_stage:
            if (source!=stage_prefix+name or not name.startswith("stage_"+fp+"_")
                or set(rows.execution_commit)!={os.environ["GITHUB_SHA"]} or
                set(rows.feature_commit)!={p["feature_commit"]}):
                raise ValueError("Staged native data has unexpected lineage")
            target=matrix.URL+tag+"/"+name
            result.loc[rows.index,"asset_url"]=target
            for r in result.loc[rows.index].itertuples(index=False):
                if validate_member_lineage(r):raise ValueError("Unexpected native alias")
            source_tag=TAG
        else:
            for r in rows.itertuples(index=False):
                if (r.alias_manifest_sha256!=p["v1_source"]["manifest_sha256"] or
                    not validate_member_lineage(r)):raise ValueError("Unauthenticated v1 reference")
            source_tag=f"events-v1-{sy}"
        meta=store.meta(source_tag,name)
        if meta is None or set(rows.asset_sha256)!={meta["sha256"]}:
            raise ValueError("Bundle digest differs from release inventory")
        if is_stage:
            existing=store.meta(tag,name)
            if existing is not None and existing!=meta:raise ValueError("Conflicting official bundle")
        groups.append((is_stage,source_tag,name,meta,rows))

    # Validate canonical metadata conflicts before publishing any bundle.
    final_guard=folder/guard_name;shutil.copyfile(gp,final_guard)
    final_index=folder/index_name
    guard(end);raw_index=ip.read_bytes()
    for source,count in df.loc[native,"asset_url"].value_counts().items():
        old_url=source.encode();new_url=(matrix.URL+tag+"/"+source.rsplit("/",1)[1]).encode()
        if raw_index.count(old_url)!=count:raise ValueError("Ambiguous staged URL rewrite")
        raw_index=raw_index.replace(old_url,new_url)
    final_index.write_bytes(raw_index)
    guard(end)
    pd.testing.assert_frame_equal(pd.read_csv(final_index),result,check_exact=True)
    for final in (final_guard,final_index):
        old=store.meta(tag,final.name)
        if old is not None and old!={"bytes":final.stat().st_size,"sha256":_digest(final,end)}:
            raise ValueError("Conflicting official metadata")
    for is_stage,source_tag,name,meta,rows in sorted(groups,key=lambda g:g[0]):
        temp=folder/name
        try:
            store.read(source_tag,name,temp,meta)
            _check_archive(temp,rows,is_stage,end)
            if is_stage:store.write(tag,temp)
        finally:
            temp.unlink(missing_ok=True)
    store.write(tag,final_guard)
    # Last and only visibility signal for the official score/read pipelines.
    store.write(tag,final_index)
    return True


def promote_or_publish(p):
    _runner()
    _frozen(p,datetime.now(timezone.utc))
    prepared=None
    if p.get("stage_slot") and _eligible(p):
        sy,y,end=_identity(p)
        store=Store(end)
        try:
            if store.meta(TAG,_pointer(p)) is not None:
                fp,prepared=_snapshot(p)
                with tempfile.TemporaryDirectory(prefix="stage-promote-") as work:
                    if _promote(p,fp,store,Path(work)):
                        print(f"{sy} {y} verified immutable stage promoted",flush=True)
                        return True
        except (ValueError,TypeError,KeyError,OSError,RuntimeError,AssertionError,subprocess.SubprocessError,tarfile.TarError,requests.RequestException) as exc:
            print(f"{sy} {y} stage unavailable: {type(exc).__name__}: {exc}",flush=True)
        if COUNTS["guard_blocked"]:raise ValueError("Seal guard blocked a stage operation")
    matrix.publish(p,prepared=prepared)
    return False


def _smoke():
    """Local synthetic-only checks; never opens any real release or market surface."""
    import io
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import ExitStack
    from unittest.mock import patch
    import numpy as np
    import score_job
    import sys
    module=sys.modules[__name__]
    h=lambda b:hashlib.sha256(b).hexdigest()
    sy="SYNTHUSDT";y=2020;pin="b"*64;rev="a"*40
    p={"version":"v2","role":"training","symbol":sy,"year":y,"years":[y],"funding_tag":"synthetic",
       "stage_slot":"1"*20,"feature_commit":rev,"markers":{"L1":{"status":"OK"}},
       "v1_source":{"plan":{"symbol":sy},"manifest_sha256":pin},"ranks_complete":True,"peers":[]}
    dates=pd.date_range("2020-01-01",periods=60,tz="UTC",freq="min")
    base=pd.DataFrame({"close":np.arange(60.),"funding_settlement":np.zeros(60)},index=dates)
    ctx={"btc":base.close.copy()}
    fallback=[]
    class Memory:
        def __init__(self):
            self.items={};self.lock=threading.Lock();self.writes=[]
        def meta(self,tag,name,refresh=False):
            with self.lock:
                body=self.items.get((tag,name))
            return None if body is None else {"sha256":h(body),"bytes":len(body)}
        def write(self,tag,path):
            body=path.read_bytes()
            with self.lock:
                prev=self.items.setdefault((tag,path.name),body)
                if prev!=body:raise ValueError("immutable conflict")
                self.writes.append((tag,path.name))
            return self.meta(tag,path.name)
        def read(self,tag,name,dest,expected,limit=CAP):
            if self.meta(tag,name)!=expected or expected["bytes"]>limit:raise ValueError("release integrity")
            dest.write_bytes(self.items[tag,name])
    mem=Memory(); official=f"events-v2-{sy}"; original=f"events-v1-{sy}"; source={}
    def tar_bytes(name,content):
        buf=io.BytesIO()
        with tarfile.open(fileobj=buf,mode="w") as tar:
            info=tarfile.TarInfo(name);info.size=len(content);tar.addfile(info,io.BytesIO(content))
        return buf.getvalue()
    def pub(plan,*,prepared=None,publication=None):
        if publication is None:
            fallback.append(plan["stage_slot"]);return
        folder=publication.folder;rows=[]
        for alias,kind in ((False,"features"),(True,"labels")):
            version_="v1" if alias else "v2"
            member=f"{kind}_{sy}_{version_}_{y}_1m.parquet"
            body=b"synthetic member "+kind.encode()
            bundle=("source" if alias else publication.prefix+"matrix")+".tar"
            path=folder/bundle;path.write_bytes(tar_bytes(member,body))
            if alias:mem.write(original,path)
            else:publication.put(TAG,[path])
            row=dict(symbol=sy,role="training",year=y,version=version_,timeframe="1m",kind=kind,rows=3,
                     sha256=h(body),asset_url=matrix.URL+(original if alias else TAG)+"/"+bundle,
                     member=member,asset_sha256=h(path.read_bytes()),byte_offset=512,byte_length=len(body),
                     feature_commit=rev,execution_commit=rev,alias_version="v1" if alias else "",
                     alias_manifest_sha256=pin if alias else "",overlay_v1_manifest_sha256=pin,
                     overlay_changed_ids="[]")
            if alias:source[member]=next(pd.DataFrame([row]).itertuples(index=False))
            rows.append(dict(row,version="v2"))
        index=folder/f"manifest_{sy}_v2_{y}.csv";pd.DataFrame(rows).to_csv(index,index=False)
        g=folder/f"guards_{sy}_v2_{y}.json"
        g.write_bytes(_json({"symbol":sy,"year":y,"version":"v2","guard_blocked":0,"optional_layer_gaps":[],
                             "minute_overlay":{"source_manifest_sha256":pin}}))
        publication.put(TAG,[g,index])
    with tempfile.TemporaryDirectory() as work,ExitStack() as stack:
        folder=Path(work);minute=folder/"minute";minute.mkdir()
        stack.enter_context(patch.dict(os.environ,{"GITHUB_SHA":rev,"GITHUB_ACTIONS":"true"}))
        stack.enter_context(patch.object(matrix,"CACHE",folder))
        stack.enter_context(patch.object(matrix,"inputs",return_value=base))
        stack.enter_context(patch.object(matrix,"publish",side_effect=pub))
        stack.enter_context(patch.object(module,"peer_context",return_value=ctx))
        stack.enter_context(patch.object(module,"enrich_minutes",side_effect=lambda *a:a[-1].assign(open_interest=5.0)))
        stack.enter_context(patch.object(module,"Store",side_effect=lambda _:mem))
        stack.enter_context(patch.object(score_job,"_source_rows",return_value=source))
        fp,_=_snapshot(p)
        assert _snapshot(dict(p,mode="stage",stage_freeze_authority="cutoff"))[0]==fp
        assert _snapshot(dict(p,role="transfer"))[0]!=fp
        assert _snapshot(dict(p,markers={"L1":{"status":"FAILED"}}))[0]!=fp
        base.iloc[0,1]=.003
        assert _snapshot(p)[0]!=fp
        base.iloc[0,1]=0
        ctx["btc"].iloc[2]=781.
        assert _snapshot(p)[0]!=fp
        ctx["btc"].iloc[2]=2.
        (minute/f"minutes_{sy}_{y}.parquet").write_bytes(b"synthetic raw source bytes")
        assert _snapshot(p)[0]!=fp
        moved=minute/f"minutes_{sy}_{y}.parquet";moved.unlink()
        assert not _eligible(dict(p,markers={"L1":{"status":"OK"},"L3":{"status":"OK"}}))
        for early in ("cutoff","all_terminal"):
            try:_frozen(dict(p,stage_freeze_authority=early),datetime(2026,12,2,18,tzinfo=timezone.utc))
            except ValueError:pass
            else:raise AssertionError("early official publication")
        _frozen(dict(p,stage_freeze_authority="all_terminal",markers={k:{"status":"UNAVAILABLE"} for k in ("L1","L2","L3","L4")}),CUTOFF)
        with ThreadPoolExecutor(2) as pool:
            assert list(pool.map(prepare,[p,p]))==[True,True]
        assert not any(tag==official for tag,name in mem.writes)
        assert mem.writes[-1]==(TAG,_pointer(p))
        with ThreadPoolExecutor(2) as pool:
            official_plan=dict(p,stage_freeze_authority="cutoff")
            with patch.object(module,"_frozen",side_effect=lambda v,now:_frozen_original(v,CUTOFF)):
                assert list(pool.map(promote_or_publish,[official_plan,official_plan]))==[True,True]
        index=f"manifest_{sy}_v2_{y}.csv"
        assert mem.writes[-1]==(official,index)
        result=pd.read_csv(io.BytesIO(mem.items[official,index]))
        assert len(result)==2 and sum(result.asset_url.str.startswith(matrix.URL+original+"/"))==1
        assert not result.asset_url.str.contains(TAG).any()
        pointer=_pointer(p);ptr=json.loads(mem.items[TAG,pointer]);ip=ptr["manifest"]["name"]
        clean_index=mem.items[TAG,ip];clean_ptr=mem.items[TAG,pointer]
        rows=pd.read_csv(io.BytesIO(clean_index));rows.loc[0,"byte_offset"]=513
        new=rows.to_csv(index=False).encode();mem.items[TAG,ip]=new
        ptr["manifest"].update(sha256=h(new),bytes=len(new));mem.items[TAG,pointer]=_json(ptr)
        for key in list(mem.items):
            if key[0]==official:del mem.items[key]
        with patch.object(module,"_frozen",side_effect=lambda v,now:_frozen_original(v,CUTOFF)):
            assert not promote_or_publish(official_plan) and (official,index) not in mem.items
            mem.items[TAG,ip]=clean_index;mem.items[TAG,pointer]=clean_ptr
            bundle=rows.loc[0,"asset_url"].rsplit("/",1)[1]
            old=mem.items[TAG,bundle];mem.items[TAG,bundle]=b"x"+old[1:]
            assert not promote_or_publish(official_plan) and (official,index) not in mem.items
            mem.items[TAG,bundle]=old
            assert not promote_or_publish(dict(official_plan,role="transfer"))
            assert len(fallback)==3
    print("Synthetic stage passed: 2 simultaneous prepares and 2 promotions, 1 authenticated v1 alias, "
          "mutable funding/context/marker/source/code-plan gate, 2 early freeze rejections, "
          "3 safe fresh fallbacks; corrupt inputs emitted 0 official manifests.")


if __name__=="__main__":
    import sys
    if sys.argv[1:]!=["--smoke"]:raise SystemExit("use --smoke for isolated synthetic verification")
    _frozen_original=_frozen
    _smoke()
