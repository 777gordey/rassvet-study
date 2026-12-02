"""Causal directional changes and event-time first passage labels."""
import numpy as np
import pandas as pd
from numba import njit
from sealed_data import SEAL

ZIGZAG=(.003,.006,.01,.02,.04,.08)
HORIZONS=(1,5,15,60,240)
MULT=(.5,1.,1.5,2.,3.)


@njit(cache=True)
def swings(close,volume,times,cut):
    size=len(close)
    # At most one confirmation and one pullback observation per bar.
    starts=np.empty(2*size,np.int64); ends=np.full(2*size,-1,np.int64)
    dirs=np.empty(2*size,np.int8); outcomes=np.zeros(2*size,np.int8)
    kind=np.empty(2*size,np.int8); speed=np.full(2*size,np.nan); intensity=speed.copy()
    if size==0: return starts[:0],ends[:0],dirs[:0],outcomes[:0],kind[:0],speed[:0],intensity[:0]
    vol=np.empty(size+1); vol[0]=0
    for i in range(size): vol[i+1]=vol[i]+volume[i]
    n=0; pending=0; direction=0; lo=0; hi=0; extreme=0; origin=0; adverse=-1; bounced=False
    for i in range(1,size):
        c=close[i]
        if direction==0:
            if c>=close[lo]*(1+cut): direction=1; origin=lo
            elif c<=close[hi]*(1-cut): direction=-1; origin=hi
            else:
                if c<close[lo]: lo=i
                if c>close[hi]: hi=i
                continue
            extreme=i; starts[n]=i; dirs[n]=direction; kind[n]=0; n+=1
            continue
        extend=direction*(c-close[extreme])>0
        reverse=direction*(c/close[extreme]-1)<=-cut
        if extend or reverse:
            for j in range(pending,n):
                ends[j]=i; outcomes[j]=1 if reverse else 0
            pending=n
            if reverse:
                direction=-direction; origin=extreme
                starts[n]=i; dirs[n]=direction; kind[n]=0; n+=1
            extreme=i; adverse=-1; bounced=False
            continue
        if direction*(c-close[extreme])>=0: continue
        event_kind=-1
        if adverse<0:
            adverse=i; event_kind=1
        elif direction*(c-close[adverse])<0:
            adverse=i
        elif not bounced and direction*(c-close[adverse])>0:
            bounced=True; event_kind=2
        if event_kind<0: continue
        starts[n]=i; dirs[n]=direction; kind[n]=event_kind
        imp_duration=times[extreme]-times[origin]; pull_duration=times[adverse]-times[extreme]
        imp=abs(close[extreme]/close[origin]-1); pull=abs(close[adverse]/close[extreme]-1)
        if imp>0 and imp_duration>0 and pull_duration>0:
            speed[n]=(pull/pull_duration)/(imp/imp_duration)
            vi=(vol[extreme+1]-vol[origin+1])/(extreme-origin)
            vp=(vol[adverse+1]-vol[extreme+1])/(adverse-extreme)
            if vi>0: intensity[n]=vp/vi
        n+=1
    return starts[:n],ends[:n],dirs[:n],outcomes[:n],kind[:n],speed[:n],intensity[:n]


def swing_events(bars,cut):
    index=bars.index
    a,b,d,y,k,s,v=swings(bars.close.to_numpy(float),bars.volume.to_numpy(float),index.as_unit("ms").asi8,cut)
    ok=b>=0; a,b,d,y,k,s,v=[z[ok] for z in (a,b,d,y,k,s,v)]
    return pd.DataFrame({"timestamp":index.take(a),"resolution":index.take(b),"direction":d,"reverse":y,
                         "event_type":np.asarray(["turn","pullback_onset","pullback_bounce"])[k],
                         "pullback_speed_ratio":s,"pullback_volume_ratio":v})


@njit(cache=True)
def _cusum(ret,vol):
    pos=0.; neg=0.; out=np.zeros(len(ret),np.int8)
    for i in range(len(ret)):
        if not np.isfinite(vol[i]) or not np.isfinite(ret[i]) or vol[i]<=0: continue
        pos=max(0.,pos+ret[i]); neg=min(0.,neg+ret[i])
        if neg < -vol[i]: out[i]=-1; neg=0.
        elif pos > vol[i]: out[i]=1; pos=0.
    return out


def cusum_events(bars):
    ret=np.log(bars.close).diff()
    d=_cusum(ret.to_numpy(),ret.rolling(20).std().shift(1).to_numpy())
    ii=bars.index[d!=0]
    return pd.DataFrame({"timestamp":ii,"resolution":ii,"direction":d[d!=0],"reverse":np.nan,
                         "event_type":"cusum","pullback_speed_ratio":np.nan,"pullback_volume_ratio":np.nan})


@njit(cache=True)
def paths(pos, sigmas, op,hi,lo,cl, gap, funding, step):
    n=len(pos); hs=np.array([1,5,15,60,240])*60//step
    ms=np.array([.5,1.,1.5,2.,3.])
    # gross return, funding, favourable/adverse excursions by horizon.
    result=np.full((n,2,5,5),np.nan,np.float32)
    carry=np.full_like(result,np.nan)
    mx=np.full((n,2,5),np.nan,np.float32); mn=mx.copy()
    for i in range(n):
        p=pos[i]; end=p+hs[-1]-1; sigma=sigmas[i]
        if p<0 or end>=len(cl) or gap[end]!=gap[p] or not np.isfinite(sigma) or sigma<=0: continue
        entry=op[p]
        if not np.isfinite(entry) or entry<=0: continue
        upper=entry*(1.+sigma*ms); lower=entry*(1.-sigma*ms)
        # Store first high and low touch independently. Cross-combinations
        # can be recovered when independent barrier grids are required.
        best=entry; worst=entry
        gross=np.full((2,5),np.nan); fpaid=np.zeros((2,5)); h=0
        for j in range(p,end+1):
            best=max(best,hi[j]); worst=min(worst,lo[j])
            accrued=funding[j]-funding[p]
            for m in range(5):
                for side in range(2):
                    if np.isfinite(gross[side,m]): continue
                    direction=1 if side==0 else -1
                    tp=upper[m] if side==0 else lower[m]
                    sl=lower[m] if side==0 else upper[m]
                    stop=(lo[j]<=sl if side==0 else hi[j]>=sl)
                    take=(hi[j]>=tp if side==0 else lo[j]<=tp)
                    if stop or take:
                        # Opening gaps have deterministic ordering before intrabar path.
                        if direction*(op[j]-sl)<=0 or direction*(op[j]-tp)>=0: fill=op[j]
                        else: fill=sl if stop else tp
                        gross[side,m]=direction*(fill/entry-1)*10000.
                        fpaid[side,m]=direction*accrued*10000.
            if j-p+1==hs[h]:
                for side in range(2):
                    direction=1 if side==0 else -1
                    mx[i,side,h]=((best/entry-1) if side==0 else (1-worst/entry))*10000
                    mn[i,side,h]=((worst/entry-1) if side==0 else (1-best/entry))*10000
                    for m in range(5):
                        if np.isfinite(gross[side,m]):
                            result[i,side,h,m]=gross[side,m]; carry[i,side,h,m]=fpaid[side,m]
                        else:
                            result[i,side,h,m]=direction*(cl[j]/entry-1)*10000.
                            carry[i,side,h,m]=direction*accrued*10000.
                h+=1
                if h==5: break
    return result,carry,mx,mn


def barrier_labels(times,base,step=60):
    # First execution bar whose open is at or after feature decision.
    times=pd.DatetimeIndex(times).sort_values().unique()
    times=times[times+pd.Timedelta(hours=4)<=SEAL]
    bi=base.index.as_unit("ms").asi8
    ti=times.as_unit("ms").asi8
    step_ms=step*1000
    pos=np.searchsorted(bi-step_ms,ti)
    hist=pos-1
    sig=np.log(base.close).diff().rolling(20).std().to_numpy()
    si=np.full(len(pos),np.nan)
    ok=(hist>=0)&(pos<len(base))
    matched=np.flatnonzero(ok)
    good=matched[(bi[pos[matched]]-step_ms)==ti[matched]]
    si[good]=sig[hist[good]]
    gap=np.cumsum(np.r_[False,np.diff(bi)!=step_ms])
    if "funding_settlement" in base:
        fund=base.funding_settlement.fillna(0.).cumsum().to_numpy()
    else:
        fund=np.zeros(len(base))
    gross,carry,mfe,mae=paths(pos,si,*[base[x].to_numpy(float) for x in ("open","high","low","close")],gap,fund,step)
    cols={}
    for d,side in enumerate(("long","short")):
        for h,horizon in enumerate(HORIZONS):
            cols[f"{side}_{horizon}m_mfe_bp"]=mfe[:,d,h]
            cols[f"{side}_{horizon}m_mae_bp"]=mae[:,d,h]
            for j,m in enumerate(MULT):
                prefix=f"{side}_{horizon}m_{m:g}s"
                cols[prefix+"_gross_bp"]=gross[:,d,h,j]
                cols[prefix+"_funding_bp"]=carry[:,d,h,j]
                for fee,mode in ((16,"taker"),(4,"maker")):
                    cols[prefix+"_"+mode+"_net_bp"]=gross[:,d,h,j]-carry[:,d,h,j]-fee
    df=pd.DataFrame(cols,index=times)
    return df[df.long_60m_1s_gross_bp.notna()]


def label_events(events,labels,transfer=False):
    if transfer:
        # Keep causal features and identifiers only.
        return events.drop(columns=["resolution","reverse"],errors="ignore")
    selected=events[events.timestamp.isin(labels.index)].copy()
    selected=selected[selected.resolution<=SEAL]
    if selected.empty: return selected
    ix=labels.index.get_indexer(selected.timestamp)
    direction=selected.direction.to_numpy()
    selected["net_bp"]=np.where(direction==1,labels.long_60m_1s_taker_net_bp.to_numpy()[ix],
                               labels.short_60m_1s_taker_net_bp.to_numpy()[ix])
    selected["triple_win"]=(selected.net_bp>0).astype("int8")
    selected["label_end"]=pd.concat([selected.resolution,selected.timestamp+pd.Timedelta(hours=4)],axis=1).max(axis=1)
    return selected

