"""V1 timing sensitivity for the fixed 1m / 1% pullback-onset cost diagnostic.

Same pinned training plan as study_costs.run_from_plan. Returns pooled row and
writes EVENT_FUNDING_TIMING_BOUND.csv. No update to EVENT_COST_DIAGNOSTIC.csv.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from study_costs import _private_member, _scope, _select, summarize_shard
from study_second_funding import SecondFunding


ADDITIVE=("n_finite_net","n_covered","n_unresolved","n_overlapping_observed_payment",
          "n_overlapping_nonzero_observed_payment","sum_observed_abs_bp","sum_covered_abs_bp")


def event_bounds(times, ledger):
    stats=dict.fromkeys(ADDITIVE,0)
    if not len(times):
        return stats
    times=pd.DatetimeIndex(times).sort_values()
    if times.tz is None or times.hasnans or times.has_duplicates:
        raise ValueError("expected unique, UTC-indexed training event decisions")
    left=times-pd.Timedelta(minutes=1)
    right=times+pd.Timedelta(minutes=61)
    rates,missing=ledger.window(left.min(),right.max())
    # Both endpoints included. Absolute values before summation prevent two
    # opposite payments in one event's possible path from cancelling.
    a=rates.index.searchsorted(left,side="left")
    b=rates.index.searchsorted(right,side="right")
    cumulative=np.r_[0.,np.cumsum(np.abs(rates.to_numpy(float)))]
    abs_bp=(cumulative[b]-cumulative[a])*10000.
    nz=np.r_[0,np.cumsum(rates.ne(0).to_numpy(),dtype=np.int64)]
    missing_utc=pd.DatetimeIndex(sorted(missing)) if missing else pd.DatetimeIndex([],tz="UTC")
    unresolved=left.normalize().isin(missing_utc) | right.normalize().isin(missing_utc)
    stats.update(n_finite_net=len(times),n_covered=int((~unresolved).sum()),n_unresolved=int(unresolved.sum()),
                 n_overlapping_observed_payment=int((b>a).sum()),
                 n_overlapping_nonzero_observed_payment=int((nz[b]>nz[a]).sum()),
                 sum_observed_abs_bp=math.fsum(abs_bp),sum_covered_abs_bp=math.fsum(abs_bp[~unresolved]))
    return stats


def _format(stats, **identity):
    n=stats["n_finite_net"]
    covered=stats["n_covered"]
    observed=stats["sum_observed_abs_bp"]/n if n else None
    radius=observed if n and stats["n_unresolved"]==0 else None
    return {**identity,**{k:v for k,v in stats.items() if not k.startswith("sum_")},
            "mean_observed_abs_exposure_bp":observed,
            "covered_event_mean_abs_exposure_bp":stats["sum_covered_abs_bp"]/covered if covered else None,
            "all_events_lower_timing_error_bp":None if radius is None else -radius,
            "all_events_upper_timing_error_bp":radius,
            "interpretation":"Conditional on completeness of the verified funding source; intervals include both endpoints. No error sign inferred."}


def run_from_plan(job, root):
    from score_job import _sha, manifest, manifest_path

    shards=job["shards"]
    _scope(shards)
    root=Path(root)
    root.mkdir(exist_ok=True,parents=True)
    results,table=[],[]
    ledgers={}
    for spec in shards:
        s,y=spec["symbol"],int(spec["year"])
        m=manifest(s,"v1",y)
        if _sha(manifest_path(s,"v1",y),y)!=spec["manifest_sha256"]:
            raise ValueError("funding bound manifest pin differs")
        if not m.empty and (set(m.role)!={"training"} or m.member.duplicated().any()):
            raise ValueError("duplicate or misclassified funding bound source")
        selected=m.loc[(m.timeframe=="1m")&(m.kind=="events")]
        finite_times=[]

        def batches():
            for record in selected.itertuples(index=False):
                with _private_member(record,root) as parquet:
                    if parquet.metadata.num_rows!=int(record.rows):
                        raise ValueError("funding sensitivity member row count differs")
                    for batch in parquet.iter_batches(batch_size=65536):
                        frame=batch.to_pandas()
                        part=_select(frame,y)
                        finite_times.append(part.loc[np.isfinite(part.net_bp),"timestamp"])
                        yield frame

        # Use the original cost diagnostic's full-payload duplicate/conflict
        # checks and ensure the two event denominators coincide exactly.
        original=summarize_shard(batches(),y,len(selected))
        times=pd.concat(finite_times,ignore_index=True).drop_duplicates() if finite_times else []
        if len(times)!=original["n_net"]:
            raise ValueError("finite-net cohort differs from original cost diagnostic")
        defined={**job,**spec,"role":"training","symbol":s}
        key=(s,defined.get("funding_tag"),defined.get("funding_sha256") or defined.get("funding_rest_sha256"))
        if key not in ledgers:
            ledgers[key]=SecondFunding(defined)
        stat=event_bounds(times,ledgers[key])
        results.append(stat)
        table.append(_format(stat,scope="SYMBOL_YEAR",symbol=s,year=y,
                             manifest_sha256=spec["manifest_sha256"]))
    merged={k:math.fsum(x[k] for x in results) if k.startswith("sum_") else sum(x[k] for x in results)
            for k in ADDITIVE}
    pooled=_format(merged,scope="POOLED",symbol="ALL",year=None,manifest_sha256=None)
    table.append(pooled)
    out=pd.DataFrame(table)
    out["year"]=out.year.astype("Int64")
    path=root/"EVENT_FUNDING_TIMING_BOUND.csv"
    temp=path.with_suffix(".tmp")
    out.to_csv(temp,index=False)
    temp.replace(path)
    return pooled


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plan",required=True,type=Path)
    cli.add_argument("--out",required=True,type=Path)
    args=cli.parse_args()
    print(json.dumps(run_from_plan(json.loads(args.plan.read_text(encoding="utf-8-sig")),args.out),
                     allow_nan=False))
