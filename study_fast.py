"""Compatibility and speed checks for the pinned STUDY feature library."""
import argparse
import cProfile
import gc
import hashlib
import inspect
from pathlib import Path
import pstats
import time
import types

import numpy as np
import pandas as pd

import study_features as frozen


_PIN="21d1ac9e06d626763995fcea0fd09cbeb8b7958934867bddd831fbfa2f5f1de0"


@frozen.njit
def _extreme_ages(high,low,n):
    """Monotone queues reproduce the most recent tied extremum in n+1 bars."""
    m=len(high)
    ah=np.full(m,np.nan)
    al=np.full(m,np.nan)
    capacity=n+2
    up=np.empty(capacity,np.int64)
    down=np.empty(capacity,np.int64)
    left=right=lo_left=lo_right=0
    for i in range(m):
        while left<right and up[left%capacity]<i-n:
            left+=1
        while lo_left<lo_right and down[lo_left%capacity]<i-n:
            lo_left+=1
        while left<right and high[up[(right-1)%capacity]]<=high[i]:
            right-=1
        while lo_left<lo_right and low[down[(lo_right-1)%capacity]]>=low[i]:
            lo_right-=1
        up[right%capacity]=i
        right+=1
        down[lo_right%capacity]=i
        lo_right+=1
        if i>=n:
            ah[i]=i-up[left%capacity]
            al[i]=i-down[lo_left%capacity]
    return ah,al


def _calendar_source(period_table,previous_periods,first_period,first_complete,usable,index):
    locations=period_table.index.get_indexer(previous_periods)
    valid=locations>=0
    if not usable:
        valid[:]=False
    if len(index) and not first_complete:
        valid &= (previous_periods!=first_period)
    cache={}
    def source(field):
        if field not in cache:
            a=np.full(len(index),np.nan)
            a[valid]=period_table[field].to_numpy(dtype=float)[locations[valid]]
            cache[field]=pd.Series(a,index=index)
        return cache[field]
    return source


def _load():
    # Operate solely on the exact frozen local implementation. A renamed or
    # changed source defaults to the package's original implementation.
    code=Path(frozen.__file__).read_bytes().replace(b"\r\n",b"\n")
    if hashlib.sha256(code).hexdigest()!=_PIN:
        return frozen.feature_frame,False
    env=vars(frozen).copy()
    # A separate global namespace prevents changes to frozen or other callers.
    for key,fn in vars(frozen).items():
        if isinstance(fn,types.FunctionType) and fn.__module__==frozen.__name__:
            replacement=types.FunctionType(fn.__code__,env,fn.__name__,fn.__defaults__,fn.__closure__)
            replacement.__kwdefaults__=fn.__kwdefaults__
            env[key]=replacement
    env["_extreme_ages"]=_extreme_ages
    env["_calendar_source"]=_calendar_source
    cal=inspect.getsource(frozen._calendar)
    before=cal.index("        def source(field):")
    after=cal.index('        for field in ("high","low","open"):',before)
    cal=cal[:before]+("        source=_calendar_source(per,decision_period-1,groups[0] if len(groups) "
                        "else None,valid_anchor,fits,idx)\n")+cal[after:]
    more=inspect.getsource(frozen._more)
    h='        h=hi.rolling(n+1).apply(lambda x: np.argmax(x[::-1]),raw=True)'
    l='        l=lo.rolling(n+1).apply(lambda x: np.argmin(x[::-1]),raw=True)'
    if more.count(h+"\n"+l)!=1:
        return frozen.feature_frame,False
    more=more.replace(h+"\n"+l,"        h,l=_extreme_ages(hi.to_numpy(),lo.to_numpy(),n)")
    for source in (cal,more):
        exec(compile(source,"<pinned-study-fast>","exec"),env)
    return env["feature_frame"],True


feature_frame,ACCELERATED=_load()
feature_metadata=frozen.feature_metadata


def _fixture(n,freq):
    seconds=60 if freq=="1m" else 5
    idx=pd.date_range(pd.Timestamp("2019-12-01",tz="UTC")+pd.Timedelta(seconds=seconds),
                      periods=n,freq=f"{seconds}s")
    rng=np.random.default_rng(20261202)
    cl=100*np.exp(np.cumsum(rng.normal(0,.001,n)))
    op=np.r_[cl[0],cl[:-1]]
    vo=rng.lognormal(2,.8,n)
    mid=(op+cl)*.5
    buy=vo*rng.beta(2,2,n)
    df=pd.DataFrame({"open":op,"high":np.maximum(op,cl)*(1+rng.uniform(0,.0007,n)),
                     "low":np.minimum(op,cl)*(1-rng.uniform(0,.0007,n)),"close":cl,
                     "volume":vo,"quote_volume":vo*mid,"taker_buy_volume":buy,
                     "taker_buy_quote":buy*mid,"trades":rng.integers(1,400,n),
                     "funding_rate":.0001,"mark_price":cl,"index_price":cl*1.00001},
                    index=idx)
    ctx={"btc":df.close.mul(.99),"eth":df.close.mul(1.02)}
    return df,ctx


def _run(lib,df,tf,indices,ctx,profile):
    profiler=cProfile.Profile() if profile else None
    if profiler:
        profiler.enable()
    start=time.perf_counter()
    result=lib.feature_frame(df,tf,context=ctx,sample_index=indices)
    elapsed=time.perf_counter()-start
    if profiler:
        profiler.disable()
        stats=pstats.Stats(profiler)
        ranks=sorted(stats.stats.items(),key=lambda x:-x[1][2])
        print("Top self-times: "+" | ".join(f"{key[2]}={value[2]:.2f}s" for key,value in ranks[:10]),flush=True)
        ranks=sorted(((k,v) for k,v in stats.stats.items() if "study_features" in k[0]),key=lambda x:-x[1][3])
        print("Feature blocks: "+" | ".join(f"{key[2]}={value[3]:.2f}s" for key,value in ranks[:10]),flush=True)
    return result,elapsed


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--rows",type=int,default=129600)
    cli.add_argument("--sample-every",type=int,default=8)
    cli.add_argument("--profile",action="store_true")
    cli.add_argument("--boundaries",action="store_true")
    cli.add_argument("--compare",action="store_true")
    cli.add_argument("--fast-only",action="store_true")
    opts=cli.parse_args()
    df,ctx=_fixture(opts.rows,"1m")
    t=time.perf_counter()
    frozen.feature_frame(df.iloc[:600],"1m",context=ctx,sample_index=df.index[:600:19])
    print(f"JIT/initial call {time.perf_counter()-t:.2f}s",flush=True)
    if opts.fast_only:
        import sys
        assert ACCELERATED
        _extreme_ages(df.high.to_numpy()[:100],df.low.to_numpy()[:100],25)
        F,sec=_run(sys.modules[__name__],df,"1m",df.index[::opts.sample_every],ctx,opts.profile)
    else:
        F,sec=_run(frozen,df,"1m",df.index[::opts.sample_every],ctx,opts.profile)
    print(f"{'OPTIMIZED' if opts.fast_only else 'BASELINE'} input={len(df)} outputs={F.shape} time={sec:.2f}s",flush=True)
    if opts.compare:
        import sys
        fast=sys.modules[__name__]
        assert ACCELERATED, "Frozen package hash mismatch: fallback active"
        _extreme_ages(df.high.to_numpy()[:100],df.low.to_numpy()[:100],25)
        G,fast_sec=_run(fast,df,"1m",df.index[::opts.sample_every],ctx,opts.profile)
        pd.testing.assert_frame_equal(F,G,check_exact=True)
        print(f"OPTIMIZED time={fast_sec:.2f}s speedup={sec/fast_sec:.2f}x exact cells={G.size}",flush=True)
        del G
        gaps=df.iloc[:2200].drop(index=df.index[[17,101,103,1120]]).copy()
        for key in ("high","low"):
            gaps[key]=gaps[key].round(0)  # Deliberately introduce tied extrema.
        for tf in ("1m","3m","1h","1d"):
            b=frozen.closed_bars(gaps,tf)
            if b.empty:
                continue
            test=b.index[::5]
            F1=frozen.feature_frame(b,tf,sample_index=test)
            F2=feature_frame(b,tf,sample_index=test)
            pd.testing.assert_frame_equal(F1,F2,check_exact=True)
        print("Exact against frozen for gaps, tied extrema and multiple timeframes",flush=True)
    del F
    gc.collect()
    if opts.boundaries:
        df,ctx=_fixture(2*24*3600//5,"5s")
        # Compare exactly the same 30 minutes at the beginning of day two.
        n=24*3600//5
        at=df.index[n:n+360:12]
        whole,_=_run(frozen,df,"5s",at,ctx,False)
        daily,_=_run(frozen,df.iloc[n:],"5s",at,ctx,False)
        before=whole.to_numpy()
        after=daily.to_numpy()
        lost=int(np.sum(np.isfinite(before)&~np.isfinite(after)))
        different=~np.isclose(before,after,rtol=0,atol=0,equal_nan=True)
        print(f"DAY_RESET triples={before.size} differs={different.sum()} columns={different.any(axis=0).sum()} finite_to_missing={lost}",flush=True)
