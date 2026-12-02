"""One-shot descriptive evaluation on held-out coins after a complete training freeze.

plan_transfer(root, reduction_job, transfer_sources) reads frozen training outputs
only. reserve_once(path, plan) makes the PC reservation durable. run_transfer()
requires an exclusive, durable per-symbol opening callback before reading any
transfer manifest or price. attach_transfer() writes enriched copies in another
directory, preserving every training field and never writing the TOP table.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import duckdb
import numpy as np
import pandas as pd
import requests
from numba import njit

from pit_followup import _digest,_expected_digest,_manifest
from reduce_study import _download
from sealed_data import SEAL,guard
from study_features import _groups,closed_bars
from study_score import _auc,_codes,_ranks


HOLDOUT=("BLESSUSDT","COAIUSDT","JCTUSDT","UAIUSDT")
EVENT_TYPES=("pullback_onset","pullback_bounce","cusum")
KEYS=["timestamp","event_type","threshold","direction"]
FORBIDDEN={"reverse","resolution","net_bp","label_end","triple_win","outcome","label"}
TRANSFER_COLS=["candidate_id","version","feature_id","timeframe","threshold","target","symbol",
    "training_orientation","n_fixed_events","n_eligible_labels","n_feature_events","n_valid_quarters",
    "transfer_raw_auc","transfer_oriented_auc","sign_match","status"]


def _file_sha(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def plan_transfer(root,job,transfer_sources):
    """Return pending without reading holdout assets, even if descriptors are present."""
    root=Path(root)
    if job.get("version")!="joint" or not job.get("night_complete") or not job.get("training_frozen"):
        return {"status":"PENDING","reason":"training ranking has not been frozen after a complete joint reduction","jobs":[]}
    p=root/"STUDY_REDUCTION.json"
    if not p.is_file():return {"status":"PENDING","reason":"no joint reduction receipt","jobs":[]}
    stats=json.loads(p.read_text(encoding="utf-8-sig"))
    if (stats.get("finality")!="FINAL_JOINT" or stats.get("failed_shards") or
        not stats.get("shards") or stats["shards"]!=stats.get("shards_requested") or
        stats.get("attack_coverage_complete") is not True or
        stats.get("real_pass_waiting_for_pit",0) or stats.get("shuffled_pass_waiting_for_pit",0)):
        return {"status":"PENDING","reason":"incomplete training reduction or prospective KEEP awaiting PIT","jobs":[]}
    path=root/"FEATURE_REGISTRY.csv"; top=root/"REVERSAL_ATLAS_TOP.csv"
    if not path.is_file() or not top.is_file():
        return {"status":"PENDING","reason":"training registry or TOP unavailable","jobs":[]}
    guard(SEAL);reg=pd.read_csv(path)
    if reg.empty or reg.candidate_id.duplicated().any() or "version" not in reg:
        raise ValueError("invalid frozen training registry")
    if set(job.get("peers",[])).intersection(HOLDOUT):raise ValueError("held-out coin in training universe")
    train={"registry_sha256":_file_sha(path),"top_sha256":_file_sha(top),
           "reduction_sha256":_file_sha(p),"registry_rows":len(reg),"tag":job["tag"]}
    train["freeze_id"]=_digest(train)[:24]
    source=job.get("frozen_registry_url",f"https://github.com/777gordey/rassvet-study/releases/download/{job['tag']}/FEATURE_REGISTRY.csv")
    plan={"status":"FROZEN","training":train,"jobs":[],"missing_sources":[]}
    grouped={}
    for sh in transfer_sources:
        sy=sh["symbol"]
        if sy not in HOLDOUT or sh.get("role")!="transfer" or sh["version"] not in {"v1","v2"}:
            raise ValueError("unexpected held-out source role, symbol or edition")
        key=sy,sh["version"],int(sh["year"])
        if key in grouped:raise ValueError("duplicate transfer source shard")
        try:
            _expected_digest(sh.get("manifest_sha256"))
            if not (2019<=key[2]<=2025 and key[2] in sh["years"] and
                    isinstance(sh["markers"],dict) and sh["funding_tag"]):
                raise ValueError("incomplete raw-history or DATA lineage")
        except (KeyError,TypeError,ValueError) as exc:
            plan["missing_sources"].append({"symbol":sy,"version":key[1],"year":key[2],
                                            "reason":f"pre-opening input unavailable: {exc}"})
            continue
        grouped[key]=sh
    for symbol in HOLDOUT:
        src=[s for (sy,_,_),s in grouped.items() if sy==symbol]
        if not src:
            plan["missing_sources"].append({"symbol":symbol,"reason":"no immutable held-out feature manifest"})
            continue
        plan["jobs"].append(dict(mode="transfer",role="transfer",symbol=symbol,training=train,
            registry=source,sources=src,peers=job.get("peers",[]),freeze_id=train["freeze_id"]))
    return plan


def _exclusive(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    # Never overwrite/reuse an earlier claim, including an interrupted one.
    with path.open("x",encoding="utf-8") as f:
        json.dump(obj,f,sort_keys=True);f.flush();os.fsync(f.fileno())
    return obj


def reserve_once(path,plan):
    """One permanent PC reservation for the entire held-out universe and freeze."""
    if plan.get("status")!="FROZEN" or not plan["jobs"]:raise ValueError("freeze not ready to reserve")
    return _exclusive(path,{"freeze_id":plan["training"]["freeze_id"],"training":plan["training"],
        "symbols":[j["symbol"] for j in plan["jobs"]],"unavailable":plan["missing_sources"],
        "plan_sha256":_digest(plan)})


def claim_local(directory,job):
    """Exclusive opener for a shared durable filesystem; keys do not vary with freeze ID."""
    return _exclusive(Path(directory)/(job["symbol"]+".opened.json"),
                  {"symbol":job["symbol"],"freeze_id":job["freeze_id"],"opened":True})


@njit(cache=True)
def _primary_kernel(pos,sigma,direction,op,hi,lo,cl,gap,fund,step):
    # This is the one predeclared 60m, sigma=1 primary binary outcome. The 4h
    # completeness gate, stop-first/open-gap rule and float32 fee arithmetic
    # reproduce barrier_labels without allocating its other 49 payoff series.
    out=np.full(len(pos),np.nan)
    for i in range(len(pos)):
        p=pos[i]; end=p+240*60//step-1
        if p<0 or end>=len(cl) or gap[end]!=gap[p] or not np.isfinite(sigma[i]) or sigma[i]<=0:continue
        entry=op[p];d=direction[i]
        if not np.isfinite(entry) or entry<=0:continue
        take=entry*(1+d*sigma[i]);stop=entry*(1-d*sigma[i])
        jend=p+60*60//step-1;fill=cl[jend];exit_at=jend
        for j in range(p,jend+1):
            crossed_stop=lo[j]<=stop if d>0 else hi[j]>=stop
            crossed_target=hi[j]>=take if d>0 else lo[j]<=take
            if crossed_stop or crossed_target:
                if d*(op[j]-stop)<=0 or d*(op[j]-take)>=0:fill=op[j]
                else:fill=stop if crossed_stop else take
                exit_at=j;break
        gross=np.float32(d*(fill/entry-1)*10000.)
        funding=np.float32(d*(fund[exit_at]-fund[p])*10000.)
        net=np.float32(np.float32(gross-funding)-np.float32(16))
        out[i]=1. if net>0 else 0.
    return out


def _primary(events,raw,step):
    bi=raw.index.as_unit("ms").asi8
    ti=pd.DatetimeIndex(events.timestamp).as_unit("ms").asi8
    pos=np.searchsorted(bi-step*1000,ti)
    sig=np.log(raw.close).diff().rolling(20).std().to_numpy()
    sigma=np.full(len(pos),np.nan)
    valid=np.flatnonzero((pos>0)&(pos<len(raw)))
    good=valid[bi[pos[valid]]-step*1000==ti[valid]]
    sigma[good]=sig[pos[good]-1]
    gap=np.cumsum(np.r_[False,np.diff(bi)!=step*1000])
    fund=raw.funding_settlement.fillna(0.).cumsum().to_numpy() if "funding_settlement" in raw else np.zeros(len(raw))
    return _primary_kernel(pos,sigma,events.direction.to_numpy(),*[raw[k].to_numpy(dtype=float)
        for k in ("open","high","low","close")],gap,fund,step)


def _outcomes(fixed,raw,tf,base_freq):
    from study_events import swing_events,cusum_events,ZIGZAG
    bar=closed_bars(raw,tf,base_freq)
    if bar.empty:return pd.DataFrame()
    fixed=fixed[(fixed.timestamp>=bar.index[0])&(fixed.timestamp<=bar.index[-1])].copy()
    if fixed.empty:return pd.DataFrame()
    cuts={f"{100*k:g}pct":k for k in ZIGZAG}
    generated=[]
    for _,segment in bar.groupby(_groups(bar,tf),sort=False):
        subset=fixed[(fixed.timestamp>=segment.index[0])&(fixed.timestamp<=segment.index[-1])]
        for threshold in subset.threshold.unique():
            if threshold=="cusum":
                ev=cusum_events(segment)
            elif threshold in cuts:
                ev=swing_events(segment,cuts[threshold])
            else:raise ValueError("unknown frozen event threshold")
            if len(ev):
                ev["threshold"]=threshold
                generated.append(ev.loc[ev.event_type.isin(EVENT_TYPES),KEYS+["resolution","reverse"]])
    if not generated:return pd.DataFrame()
    labels=pd.concat(generated,ignore_index=True)
    if labels.duplicated(KEYS).any() or fixed.duplicated(KEYS).any():
        raise ValueError("ambiguous held-out event join")
    out=fixed[KEYS].merge(labels,on=KEYS,how="left",validate="one_to_one")
    out["label_end"]=pd.concat([out.resolution,out.timestamp+pd.Timedelta(hours=4)],axis=1).max(axis=1)
    out=out[out.resolution.notna()&(out.label_end<=SEAL)]
    if out.empty:return out
    out["triple_win"]=_primary(out,raw,1 if base_freq=="1s" else 60)
    # Training excludes all events whose 4h price path or sigma is unavailable.
    out=out[out.triple_win.notna()]
    guard(out.label_end.max()) if len(out) else None
    return out


def _price_segments(job,source,minutes,tf):
    from study_layers import enrich_minutes,load_layers
    s,y=job["symbol"],int(source["year"])
    markers=source["markers"]
    m=enrich_minutes(markers,s,y,minutes)
    if tf not in {"1s","5s","15s","30s"}:
        yield m,"1m"; return
    keep=["open","high","low","close","volume","funding_settlement"]
    chunk=[]
    for frame in load_layers(markers,s,y,m):
        if frame.empty:continue
        frame=frame[[col for col in keep if col in frame]]
        if chunk and frame.index[0]-chunk[-1].index[-1]!=pd.Timedelta(seconds=1):
            yield pd.concat(chunk),"1s";chunk=[]
        chunk.append(frame)
    if chunk:yield pd.concat(chunk),"1s"


def _fold_metrics(selected,events,features):
    """No transfer-fitted directions, deciles, barriers or candidate selection."""
    result=[]
    if events.empty:return result
    stamp=pd.DatetimeIndex(events.timestamp)
    quarters=stamp.tz_convert(None).to_period("Q")
    for (threshold,target),g in selected.groupby(["threshold","target"],sort=False):
        for q in quarters.unique():
            m=(quarters==q)&events.threshold.eq(str(threshold))&events[target].isin([0,1])
            m &= events.label_end.lt((q+1).start_time.tz_localize("UTC"))
            ix=np.flatnonzero(m)
            if not len(ix):continue
            y=events[target].iloc[ix].to_numpy(float)
            times=stamp.take(ix)
            for r in g.itertuples(index=False):
                if r.feature_id not in features:continue
                vals=features[r.feature_id].reindex(times).to_numpy(dtype=float)
                ok=np.isfinite(vals)
                auc=_auc(_ranks(_codes(vals[ok])),y[ok]) if ok.any() else np.nan
                result.append({"candidate_id":r.candidate_id,"quarter":str(q),"n_labels":len(y),
                               "n_feature":int(ok.sum()),"raw_auc":auc})
    return result


def _verify_frozen_registry(job,work):
    freeze=job["training"]
    if job["symbol"] not in HOLDOUT or job.get("role")!="transfer" or job["freeze_id"]!=freeze["freeze_id"]:
        raise ValueError("invalid held-out claim scope")
    if job["symbol"] in job.get("peers",[]):raise ValueError("held-out symbol in frozen training universe")
    if _digest({k:v for k,v in freeze.items() if k!="freeze_id"})[:24]!=job["freeze_id"]:
        raise ValueError("training freeze digest mismatch")
    digest=_expected_digest(freeze["registry_sha256"])
    path,_=_download({"url":job["registry"],"sha256":digest},work/"registry.csv",SEAL)
    guard(SEAL)
    registry=pd.read_csv(path)
    if len(registry)!=freeze["registry_rows"] or not registry.candidate_id.is_unique:
        raise ValueError("frozen training registry changed")
    if set(registry.version).difference({"v1","v2"}):raise ValueError("unknown training edition")
    return registry


def _verify_outcome_revision(source,commit):
    digest=source.get("outcome_source_sha256")
    if not digest:
        import re
        if not re.fullmatch(r"[a-f0-9]{40}",commit):raise ValueError("unverifiable outcome revision")
        guard(SEAL)
        url=f"https://raw.githubusercontent.com/777gordey/rassvet-study/{commit}/study_events.py"
        with requests.get(url,timeout=(15,60)) as response:
            response.raise_for_status()
            digest=hashlib.sha256(response.content.replace(b"\r\n",b"\n")).hexdigest()
    b=Path(__file__).with_name("study_events.py").read_bytes().replace(b"\r\n",b"\n")
    if hashlib.sha256(b).hexdigest()!=_expected_digest(digest):
        raise ValueError("held-out outcome implementation differs from fixed event matrix revision")


def run_transfer(job,out,open_once):
    """Open one symbol once via callback. It must atomically reject repeat openings globally.

    On Actions provide a durable shared first-writer claim, not runner-local
    scratch. A Windows PC can use claim_local on its persistent study folder.
    No remote changes are performed by this module. Failed/partial jobs return
    unavailable rows; never retry the opening using a new release or freeze ID.
    """
    import matrix,score_job
    if os.environ.get("GITHUB_RUN_ATTEMPT","1")!="1":
        raise RuntimeError("re-run cannot reopen transfer evidence")
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    gaps=[];parts=[];fixed_counts={}
    symbol=job["symbol"]
    with tempfile.TemporaryDirectory(dir=out) as work:
        work=Path(work);reg=_verify_frozen_registry(job,work)
        claim=open_once(job)
        if not isinstance(claim,dict) or not claim.get("opened") or claim.get("symbol")!=symbol or claim.get("freeze_id")!=job["freeze_id"]:
            raise ValueError("no valid durable first-open receipt")
        old=(matrix.CACHE,score_job.CACHE);matrix.CACHE=score_job.CACHE=work
        seen=set()
        try:
            for src in job["sources"]:
                v=src["version"];y=int(src["year"]);key=v,y
                if src["symbol"]!=symbol or src.get("role")!="transfer" or key in seen:
                    raise ValueError("duplicate/mismatched held-out source")
                seen.add(key)
                try:
                    m,rev=_manifest(src,work)
                    _verify_outcome_revision(src,rev)
                    if "role" not in m or set(m.role)!={"transfer"} or m.kind.eq("labels").any():
                        raise ValueError("transfer manifest contains training/label tables")
                    prices=matrix.inputs(src)
                    subset=reg[reg.version.eq(v)&reg.raw_auc.notna()&reg.raw_auc.ne(.5)]
                    for tf,selection in subset.groupby("timeframe",sort=False):
                        if tf not in set(m.timeframe):continue
                        try:
                            ev=score_job.get_frame(m,tf,"events")
                            if FORBIDDEN.intersection(ev.columns) or any(
                                    str(c).endswith(("_net_bp","_gross_bp","_funding_bp","_mae_bp","_mfe_bp"))
                                    for c in ev):
                                raise ValueError("held-out features-only event asset contains outcome fields")
                            ev=ev[ev.event_type.isin(EVENT_TYPES)&ev.timestamp.dt.year.eq(y)]
                            if ev.empty:continue
                            guard(ev.timestamp.max())
                            if ev.duplicated(KEYS).any():raise ValueError("duplicate fixed held-out event")
                            recovered=[]
                            for raw,freq in _price_segments(job,src,prices,tf):
                                lab=_outcomes(ev,raw,tf,freq)
                                if len(lab):recovered.append(lab)
                            fixed_by=ev.groupby("threshold").size().to_dict()
                            for threshold,n in fixed_by.items():
                                bucket=v,tf,str(threshold)
                                fixed_counts[bucket]=fixed_counts.get(bucket,0)+int(n)
                            if not recovered:
                                gaps.append({"version":v,"year":y,"timeframe":tf,"reason":"no verifiable resolution and barrier paths"})
                                continue
                            labels=pd.concat(recovered,ignore_index=True)
                            if labels.duplicated(KEYS).any():raise ValueError("held-out event counted in overlapping paths")
                            if len(labels)<len(ev):
                                gaps.append({"version":v,"year":y,"timeframe":tf,"fixed":len(ev),
                                             "verified_path":len(labels),"reason":"unresolved, gapped or incomplete label paths"})
                            unique=selection.feature_id.unique()
                            for start in range(0,len(unique),64):
                                ids=unique[start:start+64].tolist()
                                f=score_job.get_frame(m,tf,"features",ids)
                                if f.empty:continue
                                f=f[~f.index.duplicated(keep="last")]
                                rows=_fold_metrics(selection[selection.feature_id.isin(ids)],labels,f)
                                parts.extend(rows)
                        except Exception as exc:gaps.append({"version":v,"year":y,"timeframe":tf,"reason":str(exc)})
                        finally:
                            for member in m.loc[m.timeframe==tf,"member"]:
                                (work/"members"/member).unlink(missing_ok=True)
                    del prices
                except Exception as exc:gaps.append({"version":v,"year":y,"reason":str(exc)})
        finally:
            matrix.CACHE,score_job.CACHE=old
    r=reg[["candidate_id","version","feature_id","timeframe","threshold","target","raw_auc"]].copy()
    r["symbol"]=symbol
    r["training_orientation"]=np.sign(r.pop("raw_auc")-.5)
    r["n_fixed_events"]=[fixed_counts.get((v,tf,str(th)),0) for v,tf,th in r[["version","timeframe","threshold"]].itertuples(index=False,name=None)]
    if parts:
        f=pd.DataFrame(parts)
        if f.duplicated(["candidate_id","quarter"]).any():raise ValueError("duplicate held-out coin-quarter score")
        roll=f.groupby("candidate_id").agg(n_eligible_labels=("n_labels","sum"),n_feature_events=("n_feature","sum"),
            n_valid_quarters=("raw_auc","count"),transfer_raw_auc=("raw_auc","mean")).reset_index()
        r=r.merge(roll,on="candidate_id",how="left",validate="one_to_one")
    else:
        r["n_eligible_labels"]=r["n_feature_events"]=r["n_valid_quarters"]=0
        r["transfer_raw_auc"]=np.nan
    for c in ("n_eligible_labels","n_feature_events","n_valid_quarters"):r[c]=r[c].fillna(0).astype(int)
    r["transfer_oriented_auc"]=.5+r.training_orientation*(r.transfer_raw_auc-.5)
    frozen=r.training_orientation.isin([-1,1])
    observed=frozen&r.transfer_raw_auc.notna()
    r["sign_match"]=pd.Series(pd.NA,index=r.index,dtype="boolean")
    r.loc[observed,"sign_match"]=r.training_orientation[observed].eq(np.sign(r.transfer_raw_auc[observed]-.5))
    r["status"]=np.select([~frozen,r.n_fixed_events.eq(0),r.n_eligible_labels.eq(0),r.n_feature_events.eq(0),
        r.n_valid_quarters.eq(0),observed],["UNAVAILABLE_FROZEN_DIRECTION","NO_FIXED_EVENT",
        "NO_VERIFIED_LABEL","FEATURE_UNAVAILABLE","NO_TWO_CLASS_QUARTER","OBSERVED"],default="UNAVAILABLE")
    path=out/f"transfer_stability_{symbol}_{job['freeze_id']}.parquet"
    r[TRANSFER_COLS].to_parquet(path,index=False,compression="zstd")
    receipt={"symbol":symbol,"freeze_id":job["freeze_id"],"registry_sha256":job["training"]["registry_sha256"],
        "rows":len(r),"observed":int(observed.sum()),"gaps":gaps,"claim":claim,"asset":path.name,
        "sha256":_file_sha(path),"labels_exported":0,"holdout_fits":0}
    rp=path.with_suffix(".json");rp.write_text(json.dumps(receipt,indent=2),encoding="utf-8")
    return path,rp


def attach_transfer(root,plan,descriptors,out):
    """Write enriched registry/FULL and descriptive summaries; never load a transfer price or touch TOP.

    descriptors: [{symbol,receipt:{url,sha256},data:<URL or path>}]. The receipt's
    own data checksum is mandatory. Missing symbols receive a non-observation
    status. The complete scored training registry is preserved cell for cell
    outside the two descriptive columns.
    """
    root=Path(root);out=Path(out)
    if plan.get("status")!="FROZEN":return {"status":"PENDING","reason":"training not frozen"}
    if out.resolve()==root.resolve():raise ValueError("do not overwrite the frozen source directory")
    out.mkdir(parents=True,exist_ok=True)
    if any((out/n).exists() for n in ("FEATURE_REGISTRY.csv","REVERSAL_ATLAS_FULL.parquet","TRANSFER_STABILITY_BY_COIN.parquet")):
        raise FileExistsError("choose a new immutable attachment output directory")
    train=plan["training"];regfile=root/"FEATURE_REGISTRY.csv";top=root/"REVERSAL_ATLAS_TOP.csv"
    if _file_sha(regfile)!=train["registry_sha256"] or _file_sha(top)!=train["top_sha256"]:
        raise ValueError("frozen ranking or TOP changed")
    guard(SEAL);reg=pd.read_csv(regfile,dtype=str,keep_default_na=False)
    if reg.candidate_id.duplicated().any():raise ValueError("duplicate training hypothesis")
    expected=reg.set_index("candidate_id")
    returned={}; issues=[]
    allowed={j["symbol"] for j in plan["jobs"]}
    with tempfile.TemporaryDirectory(dir=out) as work:
        work=Path(work)
        for d in descriptors:
            s=d["symbol"]
            if s not in allowed or s in returned:raise ValueError("unexpected/repeated transfer result")
            receipt_input=d["receipt"]
            if not isinstance(receipt_input,dict) or not receipt_input.get("sha256"):
                raise ValueError("transfer receipt must be checksum-pinned")
            rp,_=_download(receipt_input,work/(s+".receipt.json"),SEAL)
            receipt=json.loads(rp.read_text(encoding="utf-8-sig"))
            if (receipt.get("symbol")!=s or receipt.get("freeze_id")!=train["freeze_id"] or
                    receipt.get("registry_sha256")!=train["registry_sha256"] or
                    receipt.get("labels_exported")!=0 or receipt.get("holdout_fits")!=0):
                raise ValueError("unapproved transfer receipt")
            p,_=_download({"url":d["data"],"sha256":_expected_digest(receipt["sha256"])},
                          work/(s+".parquet"),SEAL)
            guard(SEAL);table=pd.read_parquet(p)
            if (list(table.columns)!=TRANSFER_COLS or len(table)!=len(reg) or
                    table.candidate_id.duplicated().any() or set(table.candidate_id)!=set(reg.candidate_id)
                    or not table.symbol.eq(s).all()):
                raise ValueError("invalid transfer summary scope/schema")
            table=table.set_index("candidate_id").reindex(expected.index)
            orientation=np.sign(pd.to_numeric(expected.raw_auc,errors="coerce")-.5)
            if not np.allclose(table.training_orientation,orientation,equal_nan=True):
                raise ValueError("transfer job changed training orientation")
            for k in ("version","feature_id","timeframe","threshold","target"):
                if not table[k].astype(str).equals(expected[k]):raise ValueError(f"transfer mutated {k}")
            observed=table.status.eq("OBSERVED")
            matches=orientation[observed].eq(np.sign(table.loc[observed,"transfer_raw_auc"]-.5))
            if table.loc[observed,"sign_match"].isna().any() or not np.array_equal(
                    table.loc[observed,"sign_match"].to_numpy(bool),matches.to_numpy(bool)):
                raise ValueError("invalid held-out sign comparison")
            returned[s]=table.reset_index()
            issues.extend({"symbol":s,**gap} for gap in receipt.get("gaps",[]))
        tables=[]
        for symbol in HOLDOUT:
            if symbol in returned:
                tables.append(returned[symbol]);continue
            u=reg[["candidate_id","version","feature_id","timeframe","threshold","target"]].copy()
            u["symbol"]=symbol
            u["training_orientation"]=np.sign(pd.to_numeric(reg.raw_auc,errors="coerce")-.5)
            u["n_fixed_events"]=u["n_eligible_labels"]=u["n_feature_events"]=u["n_valid_quarters"]=pd.NA
            u["transfer_raw_auc"]=u["transfer_oriented_auc"]=np.nan
            u["sign_match"]=pd.NA
            u["status"]="NO_VERIFIED_RECEIPT" if symbol in allowed else "SOURCE_UNAVAILABLE"
            tables.append(u[TRANSFER_COLS])
        all_rows=pd.concat(tables,ignore_index=True)
        all_rows["sign_match"]=all_rows.sign_match.astype("boolean")
        for c in ("n_fixed_events","n_eligible_labels","n_feature_events","n_valid_quarters"):
            all_rows[c]=all_rows[c].astype("Int64")
        all_rows.to_parquet(out/"TRANSFER_STABILITY_BY_COIN.parquet",index=False,compression="zstd")
        obs=all_rows[all_rows.status.eq("OBSERVED")]
        sums=obs.groupby("candidate_id").sign_match.agg(["count","sum"])
        enriched=reg.copy()
        enriched["transfer_coins_available"]=enriched.candidate_id.map(sums["count"]).fillna(0).astype(int)
        enriched["transfer_coins_same_sign"]=enriched.candidate_id.map(sums["sum"]).astype("Int64")
        altered={"transfer_coins_available","transfer_coins_same_sign"}
        subset=[c for c in reg if c not in altered]
        if not reg[subset].equals(enriched[subset]):raise ValueError("training field mutation")
        enriched.to_csv(out/"FEATURE_REGISTRY.csv",index=False)
        guard(SEAL)
        with duckdb.connect() as con:
            con.execute("set threads=2");con.execute("set memory_limit='3GB'")
            lookup=enriched[["candidate_id","transfer_coins_available","transfer_coins_same_sign"]]
            con.register("transfer_summary",lookup)
            source=root/"REVERSAL_ATLAS_FULL.parquet"
            names=con.execute("describe select * from read_parquet(?)",[str(source)]).df().column_name
            # Only known fixed column names can enter this generated projection.
            drop=[n for n in altered if n in names.to_list()]
            exclude=("exclude ("+",".join(drop)+")") if drop else ""
            dest=out/"REVERSAL_ATLAS_FULL.parquet"
            con.execute(f"copy (select f.* {exclude},s.transfer_coins_available,s.transfer_coins_same_sign "
                "from read_parquet(?) f left join transfer_summary s using(candidate_id)) "
                "to ? (format parquet,compression zstd)",[str(source),str(dest)])
            original=con.execute("select count(*) from read_parquet(?)",[str(source)]).fetchone()[0]
            final=con.execute("select count(*) from read_parquet(?)",[str(dest)]).fetchone()[0]
            if original!=final:raise ValueError("training atlas row count changed")
    if _file_sha(top)!=train["top_sha256"]:raise ValueError("frozen TOP changed during attachment")
    result={"freeze_id":train["freeze_id"],"received_symbols":sorted(returned),"missing_symbols":sorted(set(HOLDOUT)-set(returned)),
        "status":"COMPLETE" if len(returned)==len(HOLDOUT) and not issues else "PARTIAL",
        "training_rows":len(reg),"full_rows_preserved":int(final),"observed_symbol_hypotheses":len(obs),
        "issues":issues,"frozen_top_sha256":train["top_sha256"],"training_fields_unchanged":True,
        "training_registry_sha256":train["registry_sha256"],"labels_exported":0,"holdout_fits":0}
    (out/"TRANSFER_ATTACHMENT.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result


def _selftest():
    from study_events import swing_events,barrier_labels
    import matrix,score_job
    from unittest.mock import patch
    class ForbiddenRead:
        def __iter__(self):raise AssertionError("incomplete freeze touched holdout descriptors")
    assert plan_transfer(".",{},ForbiddenRead())["status"]=="PENDING"
    rng=np.random.default_rng(20261202);n=3200
    t=pd.date_range("2020-03-01 00:01",periods=n,freq="min",tz="UTC")
    c=100*np.exp(np.cumsum(rng.normal(0,.004,n)));o=np.r_[c[0],c[:-1]]
    raw=pd.DataFrame({"open":o,"high":np.maximum(o,c)*1.0003,"low":np.minimum(o,c)*.9997,
        "close":c,"volume":np.ones(n),"funding_settlement":np.where(np.arange(n)%480==0,.0001,0)},index=t)
    test_times=t[50:-300:17]
    ev=pd.DataFrame({"timestamp":test_times,"direction":np.where(np.arange(len(test_times))%2,1,-1)})
    actual=_primary(ev,raw,60);baseline=barrier_labels(test_times,raw)
    frozen_net=np.where(ev.direction==1,baseline.long_60m_1s_taker_net_bp,baseline.short_60m_1s_taker_net_bp)
    assert np.array_equal(actual,(frozen_net>0).astype(float))
    swing=swing_events(raw,.003);swing["threshold"]="0.3pct"
    fixed=swing.loc[swing.timestamp+pd.Timedelta(hours=4)<=t[-1],KEYS].copy()
    features=pd.DataFrame({"F_1m__A":c,"F_1m__B":np.arange(n)},index=t)
    r=pd.DataFrame(dict(candidate_id=["a","b","absent"],version="v1",feature_id=["F_1m__A","F_1m__B","F_1m__A"],
        timeframe="1m",threshold="0.3pct",target=["reverse","triple_win","reverse"],raw_auc=[.7,.3,.5],
        AUC=[.7,.7,.5],verdict=["KEEP","KILL","UNSURE"],transfer_coins_available=0,transfer_coins_same_sign=np.nan))
    m=pd.DataFrame(dict(timeframe=["1m","1m"],member=["events.parquet","features.parquet"],
                        role="transfer",kind=["events","features"]))
    source=dict(symbol=HOLDOUT[0],role="transfer",version="v1",year=2020,markers={},
                years=[2020],manifest_sha256="0"*64,funding_tag="synthetic")
    def frame_reader(_m,tf,kind,columns=None):
        f=fixed if kind=="events" else features
        return f if columns is None else f[columns]
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent.parent) as temp:
        root=Path(temp);r.to_csv(root/"FEATURE_REGISTRY.csv",index=False)
        r.head(1).to_csv(root/"REVERSAL_ATLAS_TOP.csv",index=False)
        r[["candidate_id","feature_id"]].to_parquet(root/"REVERSAL_ATLAS_FULL.parquet",index=False)
        (root/"STUDY_REDUCTION.json").write_text(json.dumps(dict(finality="FINAL_JOINT",shards=1,
            shards_requested=1,failed_shards=[],attack_coverage_complete=True)))
        request=dict(version="joint",night_complete=True,training_frozen=True,tag="synthetic",
                     peers=["BTCUSDT"],frozen_registry_url=str(root/"FEATURE_REGISTRY.csv"))
        plan=plan_transfer(root,request,[source]);assert len(plan["jobs"])==1
        reserve_once(root/"TRANSFER_ONESHOT.json",plan)
        try:reserve_once(root/"TRANSFER_ONESHOT.json",plan)
        except FileExistsError:pass
        else:raise AssertionError("duplicate reservation was accepted")
        job=plan["jobs"][0]
        def opener(j):return claim_local(root/"openings",j)
        with patch(__name__+"._manifest",return_value=(m,"synthetic")), \
                patch(__name__+"._verify_outcome_revision"),patch.object(matrix,"inputs",return_value=raw) as prices, \
                patch.object(score_job,"get_frame",side_effect=frame_reader):
            asset,receipt=run_transfer(job,root/"result",opener)
            assert prices.call_count==1
            try:run_transfer(job,root/"again",opener)
            except FileExistsError:pass
            else:raise AssertionError("held-out symbol opened twice")
            assert prices.call_count==1
        res=json.loads(receipt.read_text());assert res["observed"]==2,res
        attached=attach_transfer(root,plan,[{"symbol":job["symbol"],"data":str(asset),
            "receipt":{"url":str(receipt),"sha256":_file_sha(receipt)}}],root/"attached")
        assert attached["training_fields_unchanged"] and not (root/"attached"/"REVERSAL_ATLAS_TOP.csv").exists()
        assert attached["missing_symbols"]==sorted(HOLDOUT[1:]) and attached["observed_symbol_hypotheses"]==2
        out=pd.read_parquet(root/"attached"/"TRANSFER_STABILITY_BY_COIN.parquet")
        assert len(out)==12 and not FORBIDDEN.intersection(out.columns)
        print(json.dumps({"synthetic":True,"heldout_opens":1,"duplicate_blocked":True,
            "primary_label_parity":len(test_times),"observed_candidates":2,"stored_label_fields":0,
            "ranking_changed":False,"missing_symbols":3,"attachment_rows":len(out)}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["plan","reserve","run","attach","selftest"])
    p.add_argument("--root",type=Path);p.add_argument("--job",type=Path);p.add_argument("--sources",type=Path)
    p.add_argument("--out",type=Path);p.add_argument("--durable-claims",type=Path)
    args=p.parse_args()
    if args.action=="selftest":_selftest();raise SystemExit(0)
    if not args.job or not args.out:p.error("--job and --out are required")
    job=json.loads(args.job.read_text(encoding="utf-8-sig"))
    if args.action=="reserve":
        reserve_once(args.out,job)
    elif args.action=="run":
        if not args.durable_claims or os.environ.get("GITHUB_ACTIONS")=="true":
            p.error("CLI run requires shared durable claim storage; Actions must bind an exclusive release-claim opener")
        asset,receipt=run_transfer(job,args.out,lambda j:claim_local(args.durable_claims,j))
        print(asset.name,receipt.name)
    else:
        if not args.root or not args.sources:p.error("--root and --sources are required")
        sources=json.loads(args.sources.read_text(encoding="utf-8-sig"))
        if args.action=="plan":
            result=plan_transfer(args.root,job,sources)
            args.out.write_text(json.dumps(result,indent=2),encoding="utf-8")
        else:result=attach_transfer(args.root,job,sources,args.out)
        print(result["status"])
