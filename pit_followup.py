"""Plan targeted raw-input PIT proofs, then execute one immutable coin-year job.

python pit_followup.py plan --job reduction_plan.json --root results
python pit_followup.py run --job pit_job.json --root scratch/proofs
The PC attaches original matrix lineage (years, peers, markers, ranks_complete,
funding_tag, manifest_sha256). The runner returns one audit parquet and a
receipt. Pass that immutable parquet alongside the original audit asset in a
subsequent reduction; immutable fold scores remain identical.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import tempfile

import duckdb
import numpy as np
import pandas as pd
import requests

from sealed_data import SEAL,guard
from study_audit import _comparison,_AUDIT_COLS


def _digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),default=str).encode()).hexdigest()


def plan_followup(root,job,attempt=0):
    """Choose one observed source per needed formula, with deterministic fallback choices."""
    root=Path(root)
    if attempt not in range(5): raise ValueError("follow-up attempts must be 0..4")
    guard(SEAL)
    registry=pd.read_csv(root/"FEATURE_REGISTRY.csv")
    needed=pd.read_csv(root/"PIT_FOLLOWUP.csv")
    top=pd.read_csv(root/"ATTACK_TOP50_SHIFT.csv")
    single=job.get("version","v1")
    for tab in (registry,needed,top):
        if "version" not in tab: tab["version"]=single
    names=["version","feature_id","timeframe"]
    needed_ids=set(map(tuple,needed[names].itertuples(index=False,name=None)))
    top_ids=set(map(tuple,top[names].itertuples(index=False,name=None)))
    wanted=needed_ids|top_ids
    completed=set()
    audit_path=root/"AUDIT_COMPARISONS.parquet"
    if audit_path.is_file():
        guard(SEAL)
        a=pd.read_parquet(audit_path)
        if len(a):
            if "version" not in a:a["version"]=single
            completed=set(map(tuple,a.loc[a.check.eq("pit_raw") & a.passed.notna(),
                                          ["version","feature_id"]].itertuples(index=False,name=None)))
    wanted={x for x in wanted if (x[0],x[1]) not in completed}
    selections={}
    unresolved=[]
    eligible_shards={(s["version"],s["symbol"],int(s["year"])):s for s in job["shards"]}
    if wanted:
        subset=registry[registry[names].apply(tuple,axis=1).isin(wanted)]
        ids=subset[["candidate_id"]].drop_duplicates()
        with duckdb.connect() as conn:
            conn.register("selected_ids",ids)
            guard(SEAL)
            obs=conn.execute("""
                select a.candidate_id,a.symbol,a.year,a.n_test,a.AUC_n
                from read_parquet(?) a join selected_ids s using(candidate_id)
                where a.role='training' and a.n_test>0 and a.AUC_n>0
                """,[str(root/"REVERSAL_ATLAS_FULL.parquet")]).df()
        obs=obs.merge(subset[["candidate_id",*names,"threshold","target"]],
                      on="candidate_id",validate="many_to_one")
        # Rank available source slices strictly by coverage and immutable IDs.
        obs=obs.sort_values(["n_test","AUC_n","symbol","year","candidate_id"],
                            ascending=[False,False,True,True,True])
        choices={key:rows for key,rows in obs.groupby(names,sort=False)}
        for key in sorted(wanted):
            version,fid,tf=key
            rows=choices.get(key)
            pool=[]
            if rows is not None:
                preferred=rows[rows.candidate_id.isin(top.candidate_id)]
                others=rows[~rows.candidate_id.isin(top.candidate_id)]
                rows=pd.concat([preferred,others]).drop_duplicates(["symbol","year"])
                for r in rows.itertuples(index=False):
                    if (version,r.symbol,int(r.year)) in eligible_shards:
                        pool.append({"symbol":r.symbol,"year":int(r.year),"candidate_id":r.candidate_id,
                                     "threshold":str(r.threshold),"target":r.target,"n_test":int(r.n_test)})
            if len(pool)<=attempt:
                unresolved.append({"version":version,"feature_id":fid,"timeframe":tf,
                                   "reason":"no remaining observed coin-year with settled OOS rows"})
                continue
            selected=pool[attempt]
            where=(version,selected["symbol"],selected["year"])
            selections.setdefault(where,[]).append(dict(selected,feature_id=fid,timeframe=tf,
                statistical_candidate=key in needed_ids,top50=key in top_ids,alternatives=pool[:5]))
    jobs=[]
    for (version,symbol,year),targets in sorted(selections.items()):
        src=eligible_shards[version,symbol,year]
        # The PC can enrich these keys from the exact published matrix plan.
        lineage={k:src[k] for k in ("manifest","manifest_sha256","feature_source_sha256","feature_commit",
            "years","markers","ranks_complete","funding_tag","peers") if k in src}
        if "peers" not in lineage and job.get("peers"): lineage["peers"]=job["peers"]
        entry=dict(lineage,mode="pit",role="training",version=version,symbol=symbol,year=year,
            targets=targets,attempt=attempt,source_reduction=job.get("tag"))
        entry["proof_id"]=_digest(entry)[:16]
        jobs.append(entry)
    return {"requested_observed_formulas":len(wanted),"already_raw_audited":len(completed),
            "attempt":attempt,"jobs":jobs,"unresolved":unresolved}


def _expected_digest(value):
    s=str(value).removeprefix("sha256:").lower()
    if not re.fullmatch(r"[a-f0-9]{64}",s): raise ValueError("missing valid SHA-256 pin")
    return s


def _manifest(job,work):
    import matrix
    symbol,version,year=job["symbol"],job["version"],int(job["year"])
    if not re.fullmatch(r"[A-Z0-9]+USDT",symbol) or version not in {"v1","v2"} or not 2019<=year<=2025:
        raise ValueError("invalid study shard identity")
    name=f"manifest_{symbol}_{version}_{year}.csv"
    canonical=f"{matrix.URL}events-{version}-{symbol}/{name}"
    if job.get("manifest",canonical)!=canonical: raise ValueError("unexpected matrix manifest URL")
    expected=_expected_digest(job.get("manifest_sha256"))
    end=matrix.bound(year)
    p=matrix.fetch(canonical,work/name,end)
    guard(end)
    if hashlib.sha256(p.read_bytes()).hexdigest()!=expected: raise ValueError("manifest hash mismatch")
    guard(end)
    m=pd.read_csv(p)
    if m.empty or set(m.symbol)!={symbol} or set(m.version)!={version} or set(m.year)!={year}:
        raise ValueError("source matrix manifest is empty or has mixed lineage")
    expected_dir=f"{matrix.URL}events-{version}-{symbol}/"
    for r in m.itertuples(index=False):
        if not str(r.asset_url).startswith(expected_dir) or not re.fullmatch(r"[\w.\-]+",str(r.member)):
            raise ValueError("unapproved release member")
        if not str(r.member).endswith(".parquet") or int(r.byte_offset)<0 or not 0<int(r.byte_length)<=1_900_000_000:
            raise ValueError("invalid matrix member byte range")
        _expected_digest(r.sha256)
    if m.member.duplicated().any(): raise ValueError("duplicate matrix member")
    commits=set(m.feature_commit.dropna().astype(str))
    if len(commits)!=1: raise ValueError("matrix feature revision is ambiguous")
    commit=next(iter(commits))
    if job.get("feature_commit") and job["feature_commit"]!=commit:
        raise ValueError("feature-package revision differs from matrix manifest")
    digest=job.get("feature_source_sha256")
    if not digest:
        if not re.fullmatch(r"[0-9a-f]{40}",commit): raise ValueError("missing fetchable feature-package revision")
        guard(end)
        url=f"https://raw.githubusercontent.com/777gordey/rassvet-study/{commit}/study_features.py"
        with requests.get(url,timeout=(15,60)) as response:
            response.raise_for_status()
            digest=hashlib.sha256(response.content.replace(b"\r\n",b"\n")).hexdigest()
    local=Path(__file__).with_name("study_features.py").read_bytes().replace(b"\r\n",b"\n")
    if hashlib.sha256(local).hexdigest()!=_expected_digest(digest):
        raise ValueError("installed baseline differs from immutable feature package")
    return m,commit


def _pick_checks(stored,events,targets,symbol):
    """Cover every requested formula at an actual scored timestamp, sharing cutoffs."""
    if not len(stored) or not len(events):
        return [],[dict(t,reason="empty stored feature or event partition") for t in targets]
    evidence={}
    dates=stored.index
    for task in targets:
        fid=task["feature_id"]
        if fid not in stored: continue
        take=events.event_type.isin(["pullback_onset","pullback_bounce","cusum"])
        take &= events.threshold.astype(str).eq(str(task["threshold"]))
        take &= events[task["target"]].isin([0,1])
        valid=stored[fid].notna() & dates.isin(pd.DatetimeIndex(events.loc[take,"timestamp"]))
        evidence[fid]=np.flatnonzero(valid)
    pending={k:v for k,v in evidence.items() if len(v)}
    by_id={t["feature_id"]:t for t in targets}
    missing=[dict(t,reason="no finite feature at a matching scored event") for t in targets
             if t["feature_id"] not in pending]
    checks=[]
    # Greedy shared prefixes reduce raw recomputations; the tie breaker sees
    # only symbol/timestamp and never any outcome magnitude or feature value.
    while pending:
        coverage=np.zeros(len(dates),np.int32)
        for positions in pending.values(): coverage[positions]+=1
        best=np.flatnonzero(coverage==coverage.max())
        chosen=min(best,key=lambda i:_digest([symbol,str(dates[i]),20261202]))
        features=[]
        for fid,positions in tuple(pending.items()):
            at=np.searchsorted(positions,chosen)
            if at<len(positions) and positions[at]==chosen:
                features.append(by_id[fid]); del pending[fid]
        checks.append((dates[chosen],features))
    return checks,missing


def _second_segment(markers,symbol,year,minute,cutoff):
    from study_layers import load_layers
    # The second reader normally uses the last available minute's timestamp as
    # its requested end. Supply a bound-only row at a subminute cutoff carrying
    # exactly the past minute fields the production as-of join would see.
    if minute.index[-1]<cutoff:
        extra=minute.iloc[-1:].copy()
        if cutoff-minute.index[-1]>pd.Timedelta(seconds=59):extra[:]=np.nan
        extra.index=pd.DatetimeIndex([cutoff],name=minute.index.name)
        minute=pd.concat([minute,extra])
    pieces=[]
    for frame in load_layers(markers,symbol,year,minute):
        frame=frame.loc[:cutoff]
        if frame.empty:continue
        if pieces and frame.index[0]-pieces[-1].index[-1]!=pd.Timedelta(seconds=1):
            pieces=[]
        pieces.append(frame)
        if frame.index[-1]==cutoff:break
    if not pieces or pieces[-1].index[-1]!=cutoff:
        raise ValueError("second source missing or expired before requested decision boundary")
    return pd.concat(pieces)


def _raw_recompute(job,base,cutoff,tf,feature_ids,peer_reader):
    from study_layers import enrich_minutes,peer_context
    from study_features import closed_bars,feature_frame as baseline
    from study_fast import ACCELERATED,feature_frame as fast
    symbol,year=job["symbol"],int(job["year"])
    guard(cutoff)
    minute=enrich_minutes(job["markers"],symbol,year,base.loc[:cutoff])
    if minute.empty:raise ValueError("no raw minute history before cutoff")
    def clipped_reader(other,y,cols):
        frame=peer_reader(other,y,tuple(cols))
        return frame.loc[:cutoff] if len(frame) else frame
    context=peer_context(symbol,year,job["peers"],clipped_reader)
    if not job["ranks_complete"]:
        context={k:v for k,v in context.items() if not k.startswith("rank_") and k!="market_up_share"}
    second=tf in {"1s","5s","15s","30s"}
    raw=_second_segment(job["markers"],symbol,year,minute,cutoff) if second else minute
    bars=closed_bars(raw,tf,base_freq="1s" if second else "1m")
    if bars.empty or bars.index[-1]!=cutoff:
        raise ValueError("incomplete raw history or event missing at its closed-bar boundary")
    kwargs={"context":context,"sample_index":bars.index[-1:]}
    reference=baseline(bars,tf,**kwargs).iloc[-1].reindex(feature_ids)
    parity=None
    if ACCELERATED:
        accelerated=fast(bars,tf,**kwargs).iloc[-1].reindex(feature_ids)
        parity=bool(np.allclose(reference,accelerated,atol=0,rtol=0,equal_nan=True))
    return reference,parity


def run_followup(job,out):
    """Return local (parquet, receipt) paths. A missing source never becomes a pass."""
    import matrix
    import score_job
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    required={"years","peers","markers","ranks_complete","funding_tag","manifest_sha256","targets"}
    missing=required.difference(job)
    if missing:raise ValueError("missing exact matrix lineage: "+", ".join(sorted(missing)))
    symbol,year,version=job["symbol"],int(job["year"]),job["version"]
    if job.get("role")!="training" or symbol not in job["peers"]:
        raise ValueError("targeted scoring audit must use an official training symbol")
    proof=str(job.get("proof_id") or _digest(job)[:16])
    if not re.fullmatch(r"[0-9a-f]{16}",proof):raise ValueError("invalid proof ID")
    rows=[];gaps=[];parity_checks=[];commit=None
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        tmp=Path(tmp);old=(matrix.CACHE,score_job.CACHE)
        matrix.CACHE=score_job.CACHE=tmp
        try:
            m,commit=_manifest(job,tmp)
            # Only listing through the chosen year is needed to reproduce a
            # feature. Later research years are excluded even when preseal.
            raw_plan=dict(job,years=[int(y) for y in job["years"] if int(y)<=year])
            base=matrix.inputs(raw_plan)
            @lru_cache(maxsize=64)
            def peer_reader(s,y,cols):
                return matrix.minute_reader(s,y,list(cols))
            for tf in dict.fromkeys(t["timeframe"] for t in job["targets"]):
                targets=[t for t in job["targets"] if t["timeframe"]==tf]
                ids=list(dict.fromkeys(t["feature_id"] for t in targets))
                try:
                    stored=score_job.get_frame(m,tf,"features",ids)
                    stored=stored[~stored.index.duplicated(keep="last")]
                    stored=stored[stored.index.year==year]
                    events=score_job.get_frame(m,tf,"events",["timestamp","threshold","event_type","reverse","triple_win"])
                    if len(events):guard(events.timestamp.max())
                    checks,unavailable=_pick_checks(stored,events,targets,symbol)
                    gaps.extend(unavailable)
                    for cutoff,subset in checks:
                        fids=[s["feature_id"] for s in subset]
                        try:
                            ref,parity=_raw_recompute(job,base,cutoff,tf,fids,peer_reader)
                            parity_checks.append({"timestamp":str(cutoff),"timeframe":tf,
                                                  "accelerated_equals_baseline":parity,"features":len(fids)})
                            for fid in fids:
                                rows.append(_comparison(symbol,cutoff,fid,"pit_raw",ref[fid],stored.at[cutoff,fid]))
                        except Exception as exc:
                            gaps.extend(dict(t,reason=f"raw causal prefix unavailable: {exc}") for t in subset)
                except Exception as exc:
                    gaps.extend(dict(t,reason=f"immutable source unavailable: {exc}") for t in targets)
                finally:
                    for member in m.loc[m.timeframe==tf,"member"]:
                        (tmp/"members"/member).unlink(missing_ok=True)
            peer_reader.cache_clear()
        except Exception as exc:
            gaps.extend(dict(t,reason=f"source lineage unavailable, expired or changed: {exc}")
                        for t in job["targets"])
        finally:
            matrix.CACHE,score_job.CACHE=old
    name=f"audit_extra_{symbol}_{version}_{year}_{proof}"
    asset=out/(name+".parquet")
    a=pd.DataFrame(rows,columns=_AUDIT_COLS)
    a.to_parquet(asset,index=False,compression="zstd")
    receipt={"symbol":symbol,"version":version,"year":year,"proof_id":proof,"feature_commit":commit,
             "targets":len(job["targets"]),"numeric_checks":int(a.passed.notna().sum()),
             "passed":int(a.passed.eq(True).sum()),"failed":int(a.passed.eq(False).sum()),
             "gaps":gaps,"accelerator_parity":parity_checks,"source_manifest_sha256":job["manifest_sha256"],
             "asset":asset.name,"sha256":hashlib.sha256(asset.read_bytes()).hexdigest()}
    path=out/(name+".json");path.write_text(json.dumps(receipt,indent=2),encoding="utf-8")
    return asset,path


def _selftest():
    import matrix
    import score_job
    from study_features import feature_frame,closed_bars
    from study_layers import enrich_minutes,peer_context
    from unittest.mock import patch
    symbols=["BTCUSDT","ETHUSDT","AAAUSDT"]
    t=pd.date_range("2020-01-02T00:01Z",periods=1200,freq="min")
    rng=np.random.default_rng(20261202)
    frames={}
    for symbol in symbols:
        c=100*np.exp(np.cumsum(rng.normal(0,.001,len(t))))
        frames[symbol]=pd.DataFrame({"open":c,"high":c*1.001,"low":c*.999,"close":c,
            "volume":np.ones(len(t)),"quote_volume":c},index=t)
    def reader(symbol,y,cols):
        return frames[symbol][cols] if y==2020 else pd.DataFrame()
    symbol="AAAUSDT";year=2020;version="v1";tf="5m";cut=t[799]
    base=frames[symbol];b=closed_bars(enrich_minutes({},symbol,year,base),tf)
    ctx=peer_context(symbol,year,symbols,reader)
    ids=["F_5m__SMA__n20","F_5m__CROSS_MARKET_TREND__eth_3600s",
         "F_5m__CROSS_RELATIVE_STRENGTH__rank_return_1h"]
    features=feature_frame(b,tf,context=ctx,sample_index=pd.DatetimeIndex([cut]))[ids]
    assert features.notna().all().all(),features
    original=features.copy()
    features.loc[cut,ids[-1]]+=2.
    events=pd.DataFrame(dict(timestamp=[cut],threshold=["0.3pct"],event_type=["pullback_onset"],
                             reverse=[1],triple_win=[0]))
    manifest=pd.DataFrame(dict(timeframe=[tf,tf],member=["events.parquet","features.parquet"]))
    def read(m,tf,kind,cols):
        return (features if kind=="features" else events)[cols]
    targets=[dict(feature_id=fid,timeframe=tf,threshold="0.3pct",target="reverse") for fid in ids]
    job=dict(symbol=symbol,year=year,version=version,role="training",peers=symbols,years=[year],
             markers={},ranks_complete=True,funding_tag="synthetic",manifest_sha256="0"*64,targets=targets)
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent.parent) as tmp:
        with patch.object(matrix,"inputs",return_value=base),patch.object(matrix,"minute_reader",side_effect=reader), \
                patch.object(score_job,"get_frame",side_effect=read),patch(__name__+"._manifest",return_value=(manifest,"fixture")):
            asset,receipt=run_followup(job,tmp)
            result=json.loads(receipt.read_text())
            assert (result["passed"],result["failed"])==(2,1),result
            features=original
            asset,receipt=run_followup(job,tmp)
            result=json.loads(receipt.read_text())
            assert (result["passed"],result["failed"])==(3,0),result
    print(json.dumps({"synthetic":True,"raw_prefix_checks":3,"matched_clean":3,
                      "injected_cross_rank_mismatch_detected":True,
                      "acceleration_equal":result["accelerator_parity"]}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["plan","run","selftest"])
    p.add_argument("--job",type=Path);p.add_argument("--root",type=Path)
    p.add_argument("--attempt",type=int,default=0)
    args=p.parse_args()
    if args.action=="selftest":
        _selftest()
        raise SystemExit(0)
    if not args.job or not args.root:p.error("--job and --root are required")
    job=json.loads(args.job.read_text(encoding="utf-8-sig"))
    if args.action=="plan":
        result=plan_followup(args.root,job,args.attempt)
        (args.root/"PIT_FOLLOWUP_JOBS.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
        print(json.dumps({"jobs":len(result["jobs"]),"unresolved":len(result["unresolved"])}))
    else:
        asset,receipt=run_followup(job,args.root)
        print(asset.name,receipt.name)
