"""Publish normalized time-keyed event, feature, and label tables per coin/year."""
import gc
import hashlib
import json
import os
import re
import shutil
import sys
import tarfile
import time
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from ingest import put
from sealed_data import SEAL, guard, COUNTS, available, archive
from study_features import FRAMES, closed_bars, _groups
from study_fast import feature_frame
from study_events import ZIGZAG, swing_events, cusum_events, label_events
from study_fast_paths import barrier_labels

CACHE=Path("scratch")
REPO="777gordey/rassvet-study"
SHA=os.environ.get("GITHUB_SHA","local")
URL="https://github.com/"+REPO+"/releases/download/"
USE_FRAMES=("1m","3m","5m","15m","30m","1h","2h","4h","12h","1d","1w","1M")
EMPTY=lambda: pd.DataFrame(index=pd.DatetimeIndex([],tz="UTC",name="timestamp"))


def fetch(url,path,end,missing=False):
    guard(end)
    if path.exists(): return path
    path.parent.mkdir(parents=True,exist_ok=True)
    for attempt in range(5):
        try:
            guard(end)
            with requests.get(url,stream=True,timeout=(15,100)) as response:
                if missing and response.status_code==404: return None
                response.raise_for_status()
                tmp=path.with_suffix(".part")
                with tmp.open("wb") as file:
                    for part in response.iter_content(2**20): file.write(part)
                tmp.replace(path)
            return path
        except (OSError,requests.RequestException):
            if attempt==4: raise
            time.sleep(2**attempt)


def bound(y):
    return min(pd.Timestamp(f"{y}-12-31T23:59:59.999Z"),SEAL)


def minute_reader(symbol,year,columns=None):
    if not re.fullmatch(r"[A-Z0-9]+USDT",symbol) or not 2019<=year<=2025: return EMPTY()
    name=f"minutes_{symbol}_{year}.parquet"
    p=fetch(URL+f"events-v1-{symbol}/"+name,CACHE/"minute"/name,bound(year),missing=True)
    if p is None: return EMPTY()
    guard(bound(year))
    f=pd.read_parquet(p,columns=columns)
    if len(f):
        guard(f.index.max()-pd.Timedelta(milliseconds=1))
    return f


def save(frame,path):
    frame.to_parquet(path,compression="zstd",index=True,row_group_size=32768)


def inputs(plan):
    sym,y=plan["symbol"],plan["year"]
    obs=[]
    # Full price history until the seal settles cross-year directional labels.
    for year in sorted(plan["years"]):
        f=minute_reader(sym,year)
        if f.empty: raise ValueError(f"listed input unavailable {sym} {year}")
        obs.append(f)
    base=pd.concat(obs).sort_index()
    del obs
    base=base[~base.index.duplicated(keep="last")]
    if "funding_settlement" not in base or base.funding_settlement.isna().all():
        # Reconstruct actual settlements from checksummed historical archive and bounded REST asset.
        keys=available(sym,"fundingRate","monthly")
        ff=[archive(key,"fundingRate") for k,key in sorted(keys.items()) if int(k[:4]) in (y-1,y,y+1)]
        tag=plan["funding_tag"]
        name="funding_20251101_14.csv"
        p=fetch(URL+tag+"/"+name,CACHE/tag/name,SEAL)
        guard(SEAL); rest=pd.read_csv(p)
        rest=rest[(rest.symbol==sym)&(rest.status=="OK")]
        if len(rest):
            guard(rest.fundingTime.max())
            ff.append(pd.DataFrame({"funding_rate":rest.fundingRate.to_numpy()},index=pd.to_datetime(rest.fundingTime,unit="ms",utc=True)))
        if ff:
            ss=pd.concat(ff).sort_index()
            ss=ss[~ss.index.duplicated(keep="last")]
            # Vendor settlements can occur seconds/milliseconds after the hour.
            idx=ss.index.ceil("min")
            base["funding_settlement"]=ss.funding_rate.groupby(idx).sum().reindex(base.index,fill_value=0)
            base["funding_change"]=ss.funding_rate.diff().set_axis(idx).groupby(level=0).last().reindex(base.index,method="ffill",tolerance=pd.Timedelta("24h"))
    return base


def split_save(f,folder,stem):
    """Split by rows before GitHub's 1.9 GB cap."""
    p=folder/(stem+".parquet")
    if len(f)==0: return []
    save(f,p)
    if p.stat().st_size<=1_850_000_000: return [p]
    p.unlink()
    mid=len(f)//2
    if not mid: raise ValueError("one row too large")
    return split_save(f.iloc[:mid],folder,stem+"_a")+split_save(f.iloc[mid:],folder,stem+"_b")


def publish(plan,*,prepared=None,publication=None,l3_worker=None):
    from study_layers import peer_context,enrich_minutes,load_layers,LAYER_GAPS
    from study_l3_runs import empty_coverage
    sy,y,version=plan["symbol"],int(plan["year"]),plan["version"]
    role=plan["role"]; transfer=role=="transfer"
    tag=f"events-{version}-{sy}"
    writer=put if publication is None else publication.put
    prefix="" if publication is None else publication.prefix
    if publication is not None:tag=publication.tag
    out=CACHE/"out"; out.mkdir(parents=True,exist_ok=True)
    base=inputs(plan) if prepared is None else prepared[0]
    markers=plan.get("markers",{})
    native_seconds=version=="v2" and markers.get("L3",{}).get("status")=="OK"
    seconds=empty_coverage("NO_VERIFIED_L3","no signed L3 input")
    if native_seconds and publication is None and l3_worker is None:
        identity=[plan,SHA,os.environ.get("GITHUB_RUN_ID","local"),os.environ.get("GITHUB_RUN_ATTEMPT","1")]
        prefix="l3_"+hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:24]+"_"
    start=pd.Timestamp(f"{y}-01-01",tz="UTC"); end=min(start+pd.DateOffset(years=1),SEAL)
    peers=plan.get("peers",[])
    context=peer_context(sy,y,peers,minute_reader) if prepared is None else prepared[1]
    if not plan.get("ranks_complete"):
        context={k:v for k,v in context.items() if not k.startswith("rank_") and k!="market_up_share"}
    manifest=[]
    matched=set()
    overlay_frames=set()
    overlay_changed={}
    overlay_coverage={}
    source=plan.get("v1_source",{})
    source_pin=source.get("manifest_sha256","") if isinstance(source,dict) else ""

    bundle_files=[]
    bundle_bytes=0
    bundle_number=0
    def flush():
        nonlocal bundle_bytes,bundle_number
        if not bundle_files: return
        # A previous execution may already have published part of a full v2
        # matrix. Overlay bundles have their own deterministic immutable names.
        family="matrix_overlay_"+source_pin[:12] if version=="v2" and source_pin else "matrix"
        path=out/f"{prefix}{family}_{sy}_{version}_{y}_{bundle_number:03}.tar"
        with tarfile.open(path,"w") as tar:
            for member,row in bundle_files:
                info=tarfile.TarInfo(member.name)
                info.size=member.stat().st_size
                row.update(byte_offset=tar.offset+512,byte_length=info.size)
                with member.open("rb") as f: tar.addfile(info,f)
        with path.open("rb") as f: digest=hashlib.file_digest(f,"sha256").hexdigest()
        writer(tag,[path])
        for member,row in bundle_files:
            row.update(asset_url=URL+tag+"/"+path.name,asset_sha256=digest,member=member.name)
            manifest.append(row)
            member.unlink()
        path.unlink()
        bundle_number+=1; bundle_bytes=0; bundle_files.clear()

    def queue_file(path,kind,tf,rows):
        nonlocal bundle_bytes
        if bundle_bytes+path.stat().st_size+20000>=1_890_000_000: flush()
        with path.open("rb") as stream: h=hashlib.file_digest(stream,"sha256").hexdigest()
        bundle_files.append((path,dict(symbol=sy,role=role,year=y,version=version,timeframe=tf,kind=kind,
            rows=int(rows),sha256=h,feature_commit=plan.get("feature_commit",SHA),execution_commit=SHA)))
        bundle_bytes+=path.stat().st_size+1024

    def upload_frame(frame,kind,tf,part=""):
        if frame.empty: return
        stem=f"{kind}_{sy}_{version}_{y}_{tf}{part}"
        for path in split_save(frame,out,stem):
            queue_file(path,kind,tf,pd.read_parquet(path,columns=[]).shape[0])

    def interval(raw,base_freq,timeframes,partition="",upload_frame=upload_frame,matched=matched,end=end,
                 closed_bars=closed_bars,barrier_labels=barrier_labels,label_events=label_events):
        step=1 if base_freq=="1s" else 60
        for tf in timeframes:
            bars=closed_bars(raw,tf,base_freq=base_freq)
            if bars.empty: continue
            # A fixed prediction year determines feature memory. Price events and
            # their resolution may span years. No label enters feature_frame.
            events=[]
            for _,continuous in bars.groupby(_groups(bars,tf),sort=False):
                if continuous.index[-1]<start or continuous.index[0]>=end: continue
                for cut in ZIGZAG:
                    e=swing_events(continuous,cut)
                    e=e[(e.timestamp>=start)&(e.timestamp<end)]
                    e["threshold"]=f"{100*cut:g}pct"
                    if not e.empty: events.append(e)
                if tf in ("1m","5s"):
                    e=cusum_events(continuous)
                    e=e[(e.timestamp>=start)&(e.timestamp<end)]
                    e["threshold"]="cusum"
                    if not e.empty: events.append(e)
            if not events: continue
            ev=pd.concat(events,ignore_index=True)
            ev=ev[(ev.timestamp>=start)&(ev.timestamp<end)&(ev.resolution<=SEAL)]
            if ev.empty: continue
            ev=ev.sort_values(["timestamp","threshold","event_type"])
            times=pd.DatetimeIndex(ev.timestamp.unique()).sort_values()
            if transfer:
                times=times[times+pd.Timedelta(hours=4)<=SEAL]
                ev=label_events(ev[ev.timestamp.isin(times)],None,True)
            else:
                # Compute each time-keyed target table once per partition and timeframe.
                lab=barrier_labels(times,raw,step)
                ev=label_events(ev,lab)
                if ev.empty: continue
                upload_frame(lab,"labels",tf,partition)
                del lab
            if ev.empty: continue
            ix=bars.index
            times=pd.DatetimeIndex(ev.timestamp.unique()).sort_values()
            selected=ix.get_indexer(times)
            prev=ix.take(selected[selected>0]-1)
            need=times.union(prev)
            # All histories originate at listing for the aggregated clock.
            # Source after last requested row is excluded before evaluation.
            before=bars.loc[:need.max()]
            month=need.to_period("Q") if len(need)>180000 else np.zeros(len(need))
            for n,q in enumerate(pd.unique(month)):
                wanted=need[month==q]
                f=feature_frame(before.loc[:wanted[-1]],tf,context=context,sample_index=wanted)
                upload_frame(f,"features",tf,partition+f"_p{n:02}")
                del f
                gc.collect()
            for flag in ("l1_missing","l2_missing","l3_missing","l4_missing","funding_missing","layer_missing"):
                if flag in raw:
                    ev[flag]=raw[flag].reindex(ev.timestamp,method="ffill").fillna(1).to_numpy(dtype="uint8")
                elif flag=="layer_missing":
                    ev[flag]=int(any(markers.get(f"L{i}",{}).get("status")!="OK" for i in range(1,5)))
            ev["feature_prev_timestamp"]=pd.DatetimeIndex([pd.NaT] * len(ev),tz="UTC")
            loc=ix.get_indexer(ev.timestamp)
            ok=loc>0
            ev.loc[ok,"feature_prev_timestamp"]=ix.take(loc[ok]-1)
            upload_frame(ev.reset_index(drop=True),"events",tf,partition)
            matched.add(tf)
            print(f"{sy} {y} {tf} published {len(ev)} events",flush=True)
            gc.collect()
    if l3_worker is not None:
        l3_worker(interval)
        return
    if version=="v1":
        base=enrich_minutes(markers,sy,y,base)
        interval(base,"1m",USE_FRAMES)
    else:
        raw_base=base
        base=enrich_minutes(markers,sy,y,raw_base) if prepared is None else prepared[2]
        native_names=[k for k in ("open_interest","long_short_ratio","premium_index","book_imbalance","delta",
            "large_buy_quote","large_sell_quote","funding_rate","funding_missing","l1_missing","l2_missing","l3_missing",
            "l4_missing","layer_missing") if k in base]
        native_names=list(dict.fromkeys([*native_names,*(k for k in base if k not in raw_base.columns)]))
        native=base.loc[(base.index>=start)&(base.index<end),native_names]
        if not native.empty:upload_frame(native,"native","1m","_inputs")
        # Settle the minute edition independently of optional seconds.
        if source and any(isinstance(v,dict) and v.get("status")=="OK" for v in markers.values()):
            from study_layer_overlay import publish_minute_edition
            def reuse_member(record):
                manifest.append(dict(record,alias_version="v1",alias_manifest_sha256=source_pin))
            ok,overlay_frames,overlay_changed=publish_minute_edition(
                plan,raw_base,context,upload_frame,reuse_member,coverage_out=overlay_coverage,
                enriched_target=base)
            if ok:
                matched.update(overlay_frames)
        if not overlay_frames:
            if not markers: raise ValueError("no DATA layer for v2")
            raw=base
            has_native=any(k in native and native[k].notna().any() for k in ("open_interest","long_short_ratio","book_imbalance","premium_index","delta","large_buy_quote","large_sell_quote","large_trade_buy_notional","large_trade_sell_notional"))
            if has_native or matched or native_seconds:
                interval(raw,"1m",USE_FRAMES,"_minute_full" if source else "")
            elif not matched:
                raise ValueError("v2 has no verified incremental observations")
        if native_seconds:
            from study_l3_runs import PublicationError, seconds_coverage
            flush()
            ledger=None
            def input_days():
                nonlocal ledger
                for day in load_layers(markers,sy,y,base):
                    if not transfer:
                        if ledger is None:
                            from study_second_funding import SecondFunding
                            ledger=SecondFunding(plan)
                        day=ledger.attach(day)
                        missing=day["second_funding_missing"]
                        if "funding_missing" in day:missing=np.maximum(day.funding_missing.fillna(1),missing)
                        day["funding_missing"]=missing.astype("uint8")
                    yield day
            def receive(path,item):
                tf=item["tf"];kind=item["kind"];part=item["part"]
                dst=out/f"{kind}_{sy}_{version}_{y}_{tf}{part}.parquet"
                if dst.exists():raise ValueError("Duplicate selected L3 member")
                shutil.move(str(path),str(dst))
                queue_file(dst,kind,tf,item["rows"])
                if kind=="events":matched.add(tf)
                if bundle_bytes>=96*1024**2:flush()
            try:
                seconds=seconds_coverage(input_days(),plan,context,receive)
            except PublicationError:
                raise
            except Exception as exc:
                if COUNTS["guard_blocked"]:raise
                seconds=empty_coverage("FAILED",f"{type(exc).__name__}: {exc}"[:360])
                seconds["source_failed"]=True
            if seconds.get("source_failed"):
                # Minute members were flushed before native input opened. A
                # bad signed source invalidates this seconds edition, including
                # earlier trial bundles; the canonical index must omit them.
                for member,_row in bundle_files:member.unlink(missing_ok=True)
                bundle_files.clear();bundle_bytes=0
                clocks={"1s","5s","15s","30s"}
                manifest[:]=[r for r in manifest if r["timeframe"] not in clocks]
                matched.difference_update(clocks)
                for clock in seconds["clocks"].values():
                    clock.update(status="FAILED",published_seconds=0,reason=seconds["reason"])
            seconds["native_funding"]=(ledger.receipt() if ledger is not None else
                {"status":"FEATURES_ONLY" if transfer else "NO_NATIVE_TAPE_READ"})
    # A new listing may have zero fully observable events; disclose its coverage.
    flush()
    if not manifest and (base.index.year==y).sum()>240:
        raise RuntimeError("no eligible events were emitted")
    path=out/f"manifest_{sy}_{version}_{y}.csv"
    cols=["symbol","role","year","version","timeframe","kind","rows","sha256","asset_url","member","asset_sha256","byte_offset","byte_length","feature_commit","execution_commit"]
    if native_seconds:
        cols.append("seconds_coverage_status")
        for row in manifest:
            tf=row["timeframe"]
            if tf in ("1s","5s","15s","30s"):
                row["seconds_coverage_status"]=seconds["clocks"].get(tf,{}).get("status",seconds["status"])
    if overlay_frames:
        cols+=["alias_version","alias_manifest_sha256","overlay_v1_manifest_sha256","overlay_changed_ids"]
        for row in manifest:
            if row["timeframe"] in overlay_frames and row["kind"] in ("features","events","labels"):
                row["overlay_v1_manifest_sha256"]=source_pin
                row["overlay_changed_ids"]=json.dumps(sorted(overlay_changed[row["timeframe"]]),separators=(",",":"))
    pd.DataFrame(manifest,columns=cols).to_csv(path,index=False)
    guard_receipt=out/f"guards_{sy}_{version}_{y}.json"
    guard_receipt.write_text(json.dumps({"symbol":sy,"version":version,"year":y,"optional_layer_gaps":LAYER_GAPS,
        "seconds_coverage":seconds,"minute_overlay":{"source_manifest_sha256":source_pin,"timeframes":overlay_coverage},**COUNTS}))
    writer(tag,[guard_receipt])
    writer(tag,[path])
    print(json.dumps({"guard":COUNTS,"frames":sorted(matched),"files":len(manifest)}))


if __name__=="__main__":
    publish(json.loads(os.environ["SHARD"]))

