"""Quarter walk-forward scoring from hash-verified immutable event partitions."""
import gc
import hashlib
import io
import json
import os
import re
import time
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import pyarrow as pa
import pyarrow.parquet as pq

from matrix import CACHE,URL,SEAL,guard,fetch,bound,minute_reader,USE_FRAMES
from ingest import put
from study_score import score_batch,h2_counts
from study_audit import audit_features
from study_features import feature_metadata,closed_bars,feature_frame,FIXED
from study_events import ZIGZAG

VERIFIED=set()


def manifest(sy,version,year,required=True):
    name=f"manifest_{sy}_{version}_{year}.csv"
    p=fetch(URL+f"events-{version}-{sy}/"+name,CACHE/"manifest"/name,bound(year),missing=not required)
    if p is None: return pd.DataFrame()
    guard(bound(year))
    df=pd.read_csv(p)
    if len(df) and (set(df.symbol)!={sy} or set(df.year)!={year} or set(df.version)!={version}):
        raise ValueError("unexpected shard identity")
    return df


def read_member(row,columns=None):
    if not str(row.asset_url).startswith(URL+"events-") or int(row.year)>2025:
        raise ValueError("unapproved asset")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+\.parquet",str(row.member)) or ".." in row.member:
        raise ValueError("invalid Parquet member name")
    if int(row.byte_offset)<0 or not 0<int(row.byte_length)<=1_900_000_000 or int(row.byte_offset)+int(row.byte_length)>1_900_000_000:
        raise ValueError("invalid member extent")
    period=bound(int(row.year))
    guard(period)
    path=CACHE/"members"/row.member
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and (path,row.sha256) not in VERIFIED:
        with path.open("rb") as stream:
            if hashlib.file_digest(stream,"sha256").hexdigest()!=row.sha256:
                raise ValueError("cached member has a different digest")
        VERIFIED.add((path,row.sha256))
    if not path.exists():
        a=int(row.byte_offset); b=a+int(row.byte_length)-1
        for attempt in range(5):
            try:
                guard(period)
                # Retry a stale redirect with a fresh public release URL cache key.
                refresh={"retry":time.time_ns()} if attempt>=2 else None
                with requests.get(row.asset_url,params=refresh,headers={"Range":f"bytes={a}-{b}"},stream=True,timeout=(15,120)) as resp:
                    resp.raise_for_status()
                    if resp.status_code!=206 or not resp.headers.get("Content-Range","").startswith(f"bytes {a}-{b}/"):
                        raise ValueError("server did not honor requested member range")
                    h=hashlib.sha256()
                    with path.with_suffix(".part").open("wb") as stream:
                        for chunk in resp.iter_content(2**20): stream.write(chunk); h.update(chunk)
                    if h.hexdigest()!=row.sha256: raise IOError("member digest differs")
                    path.with_suffix(".part").replace(path)
                    VERIFIED.add((path,row.sha256))
                break
            except (OSError,ValueError,requests.RequestException):
                if attempt==4: raise
                time.sleep(2**attempt)
    guard(period)
    return pd.read_parquet(path,columns=columns)


def get_frame(manifest,tf,kind,columns=None):
    if manifest.empty: return pd.DataFrame()
    rows=manifest[(manifest.timeframe==tf)&(manifest.kind==kind)]
    parts=[read_member(r,columns) for r in rows.itertuples(index=False)]
    if not parts: return pd.DataFrame()
    return pd.concat(parts,ignore_index=kind=="events").sort_index()


def score(plan):
    from study_layers import peer_context,enrich_minutes
    sy,y,v=plan["symbol"],int(plan["year"]),plan["version"]
    out=CACHE/"score"; out.mkdir(parents=True,exist_ok=True)
    if plan["role"]!="training": raise ValueError("transfer-only features cannot enter the score")
    manifests=[manifest(sy,v,i,required=i==y) for i in sorted(plan["years"]) if i<=y]
    tables=pd.concat(manifests,ignore_index=True)
    if len(tables) and tables.duplicated(["year","member"]).any(): raise ValueError("repeated matrix member")
    fp=out/f"folds_{sy}_{v}_{y}.parquet"
    wp=None; audits=[]; h2=[]; tallies=[]; registry_path=out/f"batch_registry_{sy}_{v}_{y}.csv"
    audit_base=None; ctx=None
    for tf in dict.fromkeys(tables.timeframe if not tables.empty else []):
        e=get_frame(tables,tf,"events")
        if e.empty: continue
        e=e[e.event_type.isin(["pullback_onset","pullback_bounce","cusum"])].sort_values("timestamp")
        prev=e.feature_prev_timestamp
        if tf=="1M":
            adjacent=e.timestamp.eq(prev+pd.DateOffset(months=1))
        else:
            adjacent=(e.timestamp-prev).eq(pd.Timedelta(seconds=FIXED[tf]))
        e.loc[~adjacent,"feature_prev_timestamp"]=pd.NaT
        if not (e.timestamp.dt.year==y).any(): continue
        meta=feature_metadata(tf); cols=list(meta)
        # Repeated closed timestamps across neighbouring year bundles should
        # represent the same observations; keep last for as-of feature lookup.
        for block,offset in enumerate(range(0,len(cols),128)):
            ids=cols[offset:offset+128]
            f=get_frame(tables,tf,"features",ids)
            if f.empty: continue
            f=f[~f.index.duplicated(keep="last")]
            for threshold,group in e.groupby("threshold"):
                group=group.sort_values("timestamp").reset_index(drop=True)
                if block==0:
                    subset=group[group.event_type.isin(["pullback_onset","pullback_bounce"])]
                    if not subset.empty: h2.append(h2_counts(subset,symbol=sy,timeframe=tf,threshold=threshold,role="training",target_year=y))
                x=f.reindex(group.timestamp); prior=f.reindex(group.feature_prev_timestamp)
                x.index=group.index; prior.index=group.index
                result=score_batch(group,x,prior,symbol=sy,role="training",batch_id=f"{tf}_{threshold}_{block}",
                                   timeframe=tf,threshold=threshold,metadata=meta,target_year=y)
                del x,prior
                if result.empty: continue
                rows=result[~result.is_null].groupby(["feature_id","family","timeframe","threshold","target","params","definition_ref"],as_index=False,dropna=False).agg(AUC=("AUC","mean"),IC=("IC","mean"),decile_net_bp=("decile_net_bp","mean"))
                rows["verdict"]="UNSURE"; rows["reason"]="global null, multiplicity, stability and audit pending"
                rows.to_csv(registry_path,mode="a",header=not registry_path.exists(),index=False)
                # Null-only or insufficient data can change inferred types.
                for field in ("AUC","raw_auc","IC","net_bp","shift_auc","shuffle_shift_auc","paired_auc","shuffle_paired_auc"):
                    if field in result: result[field]=pd.to_numeric(result[field],errors="coerce").astype(float)
                tab=pa.Table.from_pandas(result,preserve_index=False)
                if wp is None: wp=pq.ParquetWriter(fp,tab.schema,compression="zstd")
                wp.write_table(tab.cast(wp.schema))
            del f
            gc.collect()
        if v=="v1" and tf in ("15m","1h","4h","1d"):
            if audit_base is None:
                from matrix import inputs
                audit_base=enrich_minutes(plan.get("markers",{}),sy,y,inputs(plan))
                ctx=peer_context(sy,y,plan.get("peers",[]),minute_reader)
                if not plan.get("ranks_complete"):
                    ctx={k:vv for k,vv in ctx.items() if not k.startswith("rank_") and k!="market_up_share"}
            ff=get_frame(tables[tables.year==y],tf,"features")
            if not ff.empty:
                ff=ff[~ff.index.duplicated(keep="first")]
                b=closed_bars(audit_base,tf)
                aud=audit_features(audit_base,b,ff,symbol=sy,timeframe=tf,
                                   context=ctx,target_year=y,n_triples=32)
                if not aud.empty: audits.append(aud)
                del ff,b
        # Evict cached feature files for this timeframe to bound runner disk.
        for m in tables.loc[tables.timeframe==tf,"member"].unique():
            (CACHE/"members"/m).unlink(missing_ok=True)
        print(f"score {sy} {y} {tf} finished",flush=True)
    if wp is not None: wp.close()
    else: pd.DataFrame().to_parquet(fp)
    ap=out/f"audit_{sy}_{v}_{y}.parquet"; hp=out/f"h2_{sy}_{v}_{y}.parquet"
    for p,parts in ((ap,audits),(hp,h2)):
        (pd.concat(parts,ignore_index=True) if parts else pd.DataFrame()).to_parquet(p,index=False,compression="zstd")
    if not registry_path.exists(): registry_path.write_text("feature_id,verdict,reason\n")
    tag=f"events-{v}-{sy}"
    from reduce_study import compact_fold_shard
    cp=out/f"compact_{sy}_{v}_{y}.parquet"
    compact=compact_fold_shard(fp,cp,symbol=sy,year=y,version=v)
    if compact: compact["asset"]=cp.name
    put(tag,[fp,ap,hp,registry_path]+([cp] if compact else []))
    complete=out/f"scores_{sy}_{v}_{y}_complete.json"
    complete.write_text(json.dumps({"symbol":sy,"year":y,"version":v,"folds":pq.ParquetFile(fp).metadata.num_rows,
                                   "audit_rows":sum(len(a) for a in audits),"compact":compact,"feature_commit":os.environ["GITHUB_SHA"]}))
    put(tag,[complete])


if __name__=="__main__":
    score(json.loads(os.environ["SHARD"]))

