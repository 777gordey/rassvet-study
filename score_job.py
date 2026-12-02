"""Quarter walk-forward scoring from hash-verified immutable event partitions."""
import gc
import hashlib
import inspect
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
_ALIAS_SOURCES={}
_RECEIPT_COLS=("symbol","role","year","timeframe","kind","rows","sha256","asset_url","member",
                "asset_sha256","byte_offset","byte_length","feature_commit","execution_commit")


def _sha(path,year):
    guard(bound(year))
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def manifest_path(sy,version,year):
    if not re.fullmatch(r"[A-Z0-9]+USDT",sy) or version not in ("v1","v2") or not 2019<=int(year)<=2025:
        raise ValueError("invalid study manifest coordinates")
    return CACHE/"manifest"/f"manifest_{sy}_{version}_{year}.csv"


def _source_rows(sy,year,pin):
    if not re.fullmatch(r"[0-9a-f]{64}",str(pin)):
        raise ValueError("aliased v1 manifest lacks SHA-256 pin")
    cachekey=(str(CACHE.resolve()),sy,int(year),pin)
    if cachekey not in _ALIAS_SOURCES:
        m=manifest(sy,"v1",int(year),required=True)
        if _sha(manifest_path(sy,"v1",year),year)!=pin or m.member.duplicated().any():
            raise ValueError("v1 alias source digest or cardinality mismatch")
        _ALIAS_SOURCES[cachekey]={x.member:x for x in m.itertuples(index=False)}
    return _ALIAS_SOURCES[cachekey]


def validate_member_lineage(row):
    """Accept only own-edition members or byte-identical pinned v1 references."""
    sy=str(row.symbol); version=str(row.version); year=int(row.year)
    manifest_path(sy,version,year)
    remote=str(row.asset_url)
    prefix=URL+f"events-{version}-{sy}/"
    native=remote.startswith(prefix)
    if not native:
        if (version!="v2" or str(getattr(row,"alias_version",""))!="v1"
            or not remote.startswith(URL+f"events-v1-{sy}/")):
            raise ValueError("unapproved cross-edition release member")
        pin=str(getattr(row,"alias_manifest_sha256",""))
        if pin!=str(getattr(row,"overlay_v1_manifest_sha256","")):
            raise ValueError("v2 alias pin differs from source-edition proof")
        original=_source_rows(sy,year,pin).get(row.member)
        if original is None or any(getattr(row,c)!=getattr(original,c) for c in _RECEIPT_COLS):
            raise ValueError("v2 alias disagrees with pinned v1 member")
        prefix=URL+f"events-v1-{sy}/"
    if (not re.fullmatch(r"[A-Za-z0-9_.-]+\.tar",remote[len(prefix):])
        or ".." in remote[len(prefix):] or not re.fullmatch(r"[a-f0-9]{64}",str(row.sha256))
        or not re.fullmatch(r"[a-f0-9]{64}",str(row.asset_sha256))):
        raise ValueError("invalid release member name or SHA-256")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+\.parquet",str(row.member)) or ".." in row.member:
        raise ValueError("invalid Parquet member name")
    if int(row.byte_offset)<0 or not 0<int(row.byte_length)<=1_900_000_000 or int(row.byte_offset)+int(row.byte_length)>1_900_000_000:
        raise ValueError("invalid member extent")
    return not native


def manifest(sy,version,year,required=True):
    path=manifest_path(sy,version,year)
    p=fetch(URL+f"events-{version}-{sy}/"+path.name,path,bound(year),missing=not required)
    if p is None: return pd.DataFrame()
    guard(bound(year))
    df=pd.read_csv(p)
    if len(df) and (set(df.symbol)!={sy} or set(df.year)!={year} or set(df.version)!={version}):
        raise ValueError("unexpected shard identity")
    return df


def read_member(row,columns=None):
    validate_member_lineage(row)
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


def _score_contract():
    import scipy
    import study_score
    source=Path(study_score.__file__).read_bytes().replace(b"\r\n",b"\n")
    engine=inspect.getsource(score).replace("\r\n","\n").encode()
    versions="|".join((np.__version__,pd.__version__,scipy.__version__)).encode()
    return hashlib.sha256(source+b"\0"+engine+b"\0"+versions).hexdigest()


def _verified_old_score(symbol,year,manifests,contract):
    """Return prospective complete-batch reuse proof, otherwise score normally."""
    if not any(len(m) and "overlay_v1_manifest_sha256" in m for m in manifests.values()):
        return None
    url=URL+f"events-v1-{symbol}/"
    name=f"scores_{symbol}_v1_{year}_complete.json"
    try:
        p=fetch(url+name,CACHE/"v1_scores"/name,bound(year),missing=True)
        if p is None: return None
        guard(bound(year))
        receipt=json.loads(p.read_text(encoding="utf-8"))
        if (receipt.get("symbol")!=symbol or receipt.get("year")!=year or receipt.get("version")!="v1"
            or receipt.get("score_contract_sha256")!=contract
            or not re.fullmatch(r"[a-f0-9]{64}",str(receipt.get("folds_sha256","")))):
            return None
        source=receipt.get("input_manifest_sha256",{})
        if set(source)!={str(y) for y in manifests}:return None
        # A previous missing input is a real part of its scoring cohort.
        changed={}
        for y,cur in manifests.items():
            pin=source[str(y)]
            if pin is None:
                if len(cur):return None
                continue
            if cur.empty or not _source_rows(symbol,y,pin):return None
            prior=pd.DataFrame([r._asdict() for r in _source_rows(symbol,y,pin).values()])
            frames=set(cur.timeframe)|set(prior.timeframe)
            for tf in frames:
                prev=prior[prior.timeframe.eq(tf)&prior.kind.isin(["events","features","labels"])]
                target=cur[cur.timeframe.eq(tf)&cur.kind.isin(["events","features","labels"])]
                if prev.empty and target.empty:continue
                if (prev.empty or target.empty or "overlay_changed_ids" not in target or
                    "overlay_v1_manifest_sha256" not in target or not target.overlay_v1_manifest_sha256.eq(pin).all()
                    or set(prev.kind)!={"events","features","labels"} or set(target.kind)!={"events","features","labels"}):
                    changed[tf]=None
                    continue
                if tf in changed and changed[tf] is None:continue
                alternatives=set(target.overlay_changed_ids.dropna().astype(str))
                if len(alternatives)!=1 or target.overlay_changed_ids.isna().any():
                    changed[tf]=None
                    continue
                items=json.loads(next(iter(alternatives)))
                if not isinstance(items,list) or any(not isinstance(i,str) or not i.startswith("F_"+tf+"__") for i in items):
                    changed[tf]=None
                    continue
                # Bind original event/feature/label shards to their actual parent.
                for r in target.itertuples(index=False):validate_member_lineage(r)
                changed.setdefault(tf,set()).update(items)
        verified={tf:ids for tf,ids in changed.items() if ids is not None}
        if not verified:return None
        name=f"folds_{symbol}_v1_{year}.parquet"
        folds=fetch(url+name,CACHE/"v1_scores"/name,bound(year),missing=True)
        if folds is None or _sha(folds,year)!=receipt["folds_sha256"]:return None
        guard(bound(year))
        file=pq.ParquetFile(folds)
        if file.metadata.num_rows!=receipt.get("folds") or not {"feature_id","batch_id","quarter"}<=set(file.schema.names):
            return None
        return folds,verified
    except (ValueError,TypeError,KeyError,OSError,requests.RequestException) as exc:
        print(f"v1 score reuse unavailable; full scoring retained: {type(exc).__name__}",flush=True)
        return None


def _read_old_batch(path,symbol,year,tf,threshold,batch_id,ids):
    guard(bound(year))
    result=pq.read_table(path,filters=[("batch_id","=",batch_id)]).to_pandas()
    if result.empty:return result
    allowed=result.feature_id.isin(ids)|(result.is_null & result.feature_id.str.startswith("NOISE__"+batch_id+"__"))
    if (not allowed.all() or set(result.timeframe)!={tf} or set(result.symbol)!={symbol} or
        set(result.year)!={year} or set(result.role)!={"training"} or set(result.threshold.astype(str))!={str(threshold)}):
        raise ValueError("unapproved old-score batch membership")
    return result


def score(plan):
    from study_layers import peer_context,enrich_minutes
    sy,y,v=plan["symbol"],int(plan["year"]),plan["version"]
    out=CACHE/"score"; out.mkdir(parents=True,exist_ok=True)
    if plan["role"]!="training": raise ValueError("transfer-only features cannot enter the score")
    manifests={i:manifest(sy,v,i,required=i==y) for i in sorted(set(plan["years"])) if i<=y}
    tables=pd.concat(manifests.values(),ignore_index=True)
    input_pins={str(i):_sha(manifest_path(sy,v,i),i) if manifest_path(sy,v,i).is_file() else None for i in manifests}
    contract=_score_contract()
    old_score=_verified_old_score(sy,y,manifests,contract) if v=="v2" else None
    reused_batches=0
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
            whole_alias=old_score is not None and tf in old_score[1] and set(ids).isdisjoint(old_score[1][tf])
            f=None
            if not whole_alias:
                f=get_frame(tables,tf,"features",ids)
                if f.empty: continue
                f=f[~f.index.duplicated(keep="last")]
            for threshold,group in e.groupby("threshold"):
                group=group.sort_values("timestamp").reset_index(drop=True)
                if block==0:
                    subset=group[group.event_type.isin(["pullback_onset","pullback_bounce"])]
                    if not subset.empty: h2.append(h2_counts(subset,symbol=sy,timeframe=tf,threshold=threshold,role="training",target_year=y))
                batch_id=f"{tf}_{threshold}_{block}"
                result=None
                if whole_alias:
                    try:
                        result=_read_old_batch(old_score[0],sy,y,tf,threshold,batch_id,ids)
                        reused_batches+=1
                    except (ValueError,OSError,KeyError):
                        whole_alias=False
                if result is None:
                    if f is None:
                        f=get_frame(tables,tf,"features",ids)
                        if f.empty:continue
                        f=f[~f.index.duplicated(keep="last")]
                    x=f.reindex(group.timestamp); prior=f.reindex(group.feature_prev_timestamp)
                    x.index=group.index; prior.index=group.index
                    result=score_batch(group,x,prior,symbol=sy,role="training",batch_id=batch_id,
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
                                   "audit_rows":sum(len(a) for a in audits),"compact":compact,"feature_commit":os.environ["GITHUB_SHA"],
                                   "score_contract_sha256":contract,"input_manifest_sha256":input_pins,"folds_sha256":_sha(fp,y),
                                   "complete_batches_reused":reused_batches}))
    put(tag,[complete])


if __name__=="__main__":
    score(json.loads(os.environ["SHARD"]))

