"""Exact barrier, funding and excursion queries for closed OHLC bars."""
import time
import types

import numpy as np
from numba import njit

import study_events as reference


@njit(cache=True)
def _trees(high,low):
    base=1
    while base<len(high):
        base*=2
    top=np.full(2*base,-np.inf)
    bottom=np.full(2*base,np.inf)
    top[base:base+len(high)]=high
    bottom[base:base+len(low)]=low
    for i in range(base-1,0,-1):
        top[i]=max(top[2*i],top[2*i+1])
        bottom[i]=min(bottom[2*i],bottom[2*i+1])
    return base,top,bottom


@njit(cache=True)
def _first(p,end,upper,lower,base,top,bottom):
    """Earliest bar >= p on which either barrier is reached, restricted to end."""
    node=p+base
    while True:
        # The remaining suffix is a left-to-right sequence of disjoint nodes.
        while node%2==0:
            node//=2
        if top[node]>=upper or bottom[node]<=lower:
            while node<base:
                node*=2
                if top[node]<upper and bottom[node]>lower:
                    node+=1
            i=node-base
            return i if i<=end else end+1
        node+=1
        if (node & -node)==node:
            return end+1


@njit(cache=True)
def _range(p,q,base,top,bottom,entry):
    best=entry
    worst=entry
    left,right=base+p,base+q+1
    while left<right:
        if left%2:
            best=max(best,top[left])
            worst=min(worst,bottom[left])
            left+=1
        if right%2:
            right-=1
            best=max(best,top[right])
            worst=min(worst,bottom[right])
        left//=2
        right//=2
    return best,worst


@njit(cache=True)
def _indexed(pos,sigmas,op,hi,lo,cl,gap,funding,step):
    n=len(pos)
    horizons=np.array([1,5,15,60,240])*60//step
    scales=np.array([.5,1.,1.5,2.,3.])
    result=np.full((n,2,5,5),np.nan,np.float32)
    carry=np.full_like(result,np.nan)
    mx=np.full((n,2,5),np.nan,np.float32)
    mn=mx.copy()
    base,top,bottom=_trees(hi,lo)
    for i in range(n):
        p=pos[i]
        end=p+horizons[-1]-1
        sigma=sigmas[i]
        if p<0 or end>=len(cl) or gap[end]!=gap[p] or not np.isfinite(sigma) or sigma<=0:
            continue
        entry=op[p]
        if not np.isfinite(entry) or entry<=0:
            continue
        upper=entry*(1.+sigma*scales)
        lower=entry*(1.-sigma*scales)
        touched=np.empty(5,np.int64)
        gross=np.full((2,5),np.nan)
        paid=np.zeros((2,5))
        for m in range(5):
            j=_first(p,end,upper[m],lower[m],base,top,bottom)
            touched[m]=j
            if j>end:
                continue
            for side in range(2):
                direction=1 if side==0 else -1
                tp=upper[m] if side==0 else lower[m]
                sl=lower[m] if side==0 else upper[m]
                stop=lo[j]<=sl if side==0 else hi[j]>=sl
                if direction*(op[j]-sl)<=0 or direction*(op[j]-tp)>=0:
                    fill=op[j]
                else:
                    fill=sl if stop else tp
                gross[side,m]=direction*(fill/entry-1)*10000.
                paid[side,m]=direction*(funding[j]-funding[p])*10000.
        for h in range(5):
            q=p+horizons[h]-1
            best,worst=_range(p,q,base,top,bottom,entry)
            accrued=funding[q]-funding[p]
            for side in range(2):
                direction=1 if side==0 else -1
                mx[i,side,h]=((best/entry-1) if side==0 else (1-worst/entry))*10000
                mn[i,side,h]=((worst/entry-1) if side==0 else (1-best/entry))*10000
                for m in range(5):
                    if touched[m]<=q and np.isfinite(gross[side,m]):
                        result[i,side,h,m]=gross[side,m]
                        carry[i,side,h,m]=paid[side,m]
                    else:
                        result[i,side,h,m]=direction*(cl[q]/entry-1)*10000.
                        carry[i,side,h,m]=direction*accrued*10000.
    return result,carry,mx,mn


def paths(pos,sigmas,op,hi,lo,cl,gap,funding,step):
    """Same inputs, shape, dtype, gap checks and fill rules as study_events.paths.

    Anomalous nonfinite market quotes remain the reference implementation's
    responsibility. Missing event sigma/funding is supported on the fast path.
    """
    if step not in (1,5,15,30,60) or any(np.asarray(a).dtype!=np.float64 for a in (op,hi,lo,cl)):
        return reference.paths(pos,sigmas,op,hi,lo,cl,gap,funding,step)
    if not all(np.isfinite(a).all() for a in (op,hi,lo,cl)):
        return reference.paths(pos,sigmas,op,hi,lo,cl,gap,funding,step)
    return _indexed(pos,sigmas,op,hi,lo,cl,gap,funding,step)


# Reuse the production wrapper and its seal, sigma, indexing and output names.
# Keep the frozen module's globals untouched so it stays an independent oracle.
_env=dict(reference.barrier_labels.__globals__,paths=paths)
barrier_labels=types.FunctionType(reference.barrier_labels.__code__,_env,
                                  reference.barrier_labels.__name__,reference.barrier_labels.__defaults__)


def _compare(args):
    start=time.perf_counter()
    expected=reference.paths(*args)
    normal=time.perf_counter()-start
    start=time.perf_counter()
    actual=paths(*args)
    fast=time.perf_counter()-start
    cells=0
    for left,right in zip(expected,actual):
        assert left.dtype==right.dtype and left.shape==right.shape
        np.testing.assert_array_equal(left,right)
        cells+=left.size
    return normal,fast,cells


if __name__=="__main__":
    rng=np.random.default_rng(20261202)
    # Minute case includes equality touches, market gaps, same-bar stops,
    # missing sigmas, last usable entry, day boundaries and time-limit exits.
    rows=2400
    cl=100*np.exp(np.cumsum(rng.normal(0,.0001,rows)))
    op=np.r_[cl[0],cl[:-1]]
    hi=np.maximum(op,cl)+rng.uniform(0,.02,rows)
    lo=np.minimum(op,cl)-rng.uniform(0,.02,rows)
    gap=np.cumsum(np.arange(rows)==1143,dtype=np.int64)
    paid=np.cumsum(np.where(np.arange(rows)%150==0,.0001,0.))
    for j in (20,410,1500):
        op[j]=100.; hi[j]=110.;lo[j]=90.;cl[j]=100.
    op[21]=116.;hi[21]=117.;lo[21]=115.;cl[21]=116.
    op[22]=84.;hi[22]=85.;lo[22]=83.;cl[22]=84.
    positions=np.r_[-1,np.arange(rows),[rows+1]]
    sigmas=rng.choice([.001,.01,.02,.1,np.nan,0.,-.01],size=len(positions))
    sigmas[np.flatnonzero(positions==20)]=.02
    args=(positions,sigmas,op,hi,lo,cl,gap,paid,60)
    _,_,cells=_compare(args)
    a,b,c,d=paths(np.array([20]),np.array([.02]),op,hi,lo,cl,gap,paid,60)
    np.testing.assert_allclose(a[0,:,0,0],[-100.,-100.])
    nonfinite=hi.copy()
    nonfinite[1400]=np.nan
    _compare((positions,sigmas,op,nonfinite,lo,cl,gap,paid,60))
    # Dense second-bar fixture. Signed zero, NaN and all finite values are
    # compared in the four arrays; every decision sees the full 4h horizon.
    n=86400
    cl=100*np.exp(np.cumsum(rng.normal(0,.00018,n)))
    op=np.r_[cl[0],cl[:-1]]
    hi=np.maximum(op,cl)*(1+rng.uniform(0,.0001,n))
    lo=np.minimum(op,cl)*(1-rng.uniform(0,.0001,n))
    pos=np.arange(0,n-4*3600+1,5)
    sigmas=np.exp(rng.uniform(np.log(.0001),np.log(.015),len(pos)))
    gap=np.zeros(n,np.int64)
    funding=np.cumsum((np.arange(n)%28800==0)*.0001)
    normal,fast,realcells=_compare((pos,sigmas,op,hi,lo,cl,gap,funding,1))
    print(f"1m pathological cases: exact {cells} cells. Missing-quote fallback and stop-first checks passed")
    print(f"1s dense fixture: rows={n} events={len(pos)} exact cells={realcells} baseline={normal:.3f}s fast={fast:.3f}s speedup={normal/fast:.1f}x")
