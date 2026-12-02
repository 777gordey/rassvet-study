"""Causal OHLCV features. Every index denotes the UTC instant a bar is closed.

Processes one timeframe at a time. Optional sample_index thins only the output,
after indicators are computed on all bars. Missing native inputs stay missing.
No function in this module reads market data from storage or the network.
"""
from functools import lru_cache
import math

import numpy as np
import pandas as pd

try:
    from numba import njit
except ImportError:
    def njit(fn):
        return fn


FIXED = {"1s": 1, "5s": 5, "15s": 15, "30s": 30, "1m": 60,
         "3m": 180, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600,
         "2h": 7200, "4h": 14400, "12h": 43200, "1d": 86400, "1w": 604800}
FRAMES = tuple(FIXED) + ("1M",)
REQUIRED = ("open", "high", "low", "close", "volume")
SUM_FIELDS = {"volume", "quote_volume", "trades", "taker_buy_volume",
              "taker_buy_quote", "large_buy_volume", "large_sell_volume",
              "liq_buy_notional", "liq_sell_notional", "price_squared_volume",
              "bid_flow", "ask_flow", "delta", "trade_imbalance","taker_sell_volume",
              "large_trade_buy_notional","large_trade_sell_notional","aggregated_trades"}


def _utc(index):
    if not isinstance(index, pd.DatetimeIndex) or index.tz is None:
        raise ValueError("Bar close index must be timezone aware")
    if index.has_duplicates or not index.is_monotonic_increasing:
        raise ValueError("Bar close times must be sorted and unique")
    return index.tz_convert("UTC")


def _period(index, frame):
    """Periods containing the left edge of an interval ending at index."""
    left = (index - pd.Timedelta(1, "ns")).tz_localize(None)
    if frame == "1M":
        periods = left.to_period("M")
    elif frame == "1w":
        periods = left.to_period("W-SUN")
    else:
        raise ValueError(frame)
    return periods.start_time.tz_localize("UTC"), (periods+1).start_time.tz_localize("UTC")


def closed_bars(base, timeframe, base_freq="1m"):
    """Aggregate complete regular source bars, removing any bucket with gaps.

    The source is timestamped at the exact right boundary, e.g. 00:01:00 for
    the minute beginning at 00:00:00 (not Binance's 00:00:59.999 field).
    """
    index = _utc(base.index)
    if str(base.index.tz) != "UTC":
        base = base.set_axis(index)
    if base_freq not in FIXED or timeframe not in FRAMES:
        raise ValueError("unrecognized timeframe")
    base_seconds = FIXED[base_freq]
    tick = pd.Timedelta(seconds=base_seconds)
    if ((index != index.floor(f"{base_seconds}s"))).any():
        raise ValueError("source timestamps are not exact close boundaries")
    if timeframe in FIXED and FIXED[timeframe] < base_seconds:
        raise ValueError("cannot construct finer bars from coarse data")
    if timeframe in FIXED and FIXED[timeframe] % base_seconds:
        raise ValueError("source bars straddle target close boundaries")
    if timeframe == "1M" and 86400 % base_seconds:
        raise ValueError("source bars straddle calendar month boundaries")
    if any(field not in base for field in REQUIRED):
        raise ValueError("missing required OHLCV")
    if timeframe == base_freq:
        return base.loc[base[list(REQUIRED)].notna().all(axis=1)].copy()
    if timeframe in ("1w", "1M"):
        start, end = _period(index, timeframe)
    else:
        step = pd.Timedelta(seconds=FIXED[timeframe])
        end = index.ceil(step)
        start = end - step
    if len(index) == 0:
        return base.iloc[0:0].copy()
    groups = base.groupby(end, sort=True)
    prices = {"open": "first", "high": "max", "low": "min", "close": "last"}
    rules = {key: prices.get(key, "sum" if key in SUM_FIELDS else "last") for key in base}
    out = groups.agg(rules)
    counts = groups.count()
    expected = pd.Series(((end-start)/tick).astype(int), index=end).groupby(level=0).first()
    complete = counts[list(REQUIRED)].eq(expected, axis=0).all(axis=1)
    for key in base:
        if key in SUM_FIELDS:
            out[key] = out[key].where(counts[key].eq(expected))
        elif key not in REQUIRED:
            # Last does skipna; explicitly propagate a missing final observation.
            last_rows = ~end.duplicated(keep="last")
            out[key] = pd.Series(base[key].to_numpy()[last_rows], index=end[last_rows])
    return out.loc[complete]


def _safe(numerator, denominator):
    return numerator / denominator.where(denominator != 0)


def _smooth(series, n, *, wilder=False):
    """Arithmetic seed followed by stable exponential recurrence."""
    valid = series.notna()
    if not valid.any():
        return series.copy()
    alpha = 1/n if wilder else 2/(n+1)
    starts = valid & ~valid.shift(fill_value=False)
    result = pd.Series(np.nan, index=series.index)
    for _, group in series[valid].groupby(starts.cumsum()[valid]):
        if len(group) < n:
            continue
        x = group.iloc[n-1:].copy()
        x.iloc[0] = group.iloc[:n].mean()
        result.loc[x.index] = x.ewm(alpha=alpha, adjust=False).mean().values
    return result


def _runs(sign):
    return sign.groupby(sign.ne(sign.shift()).cumsum()).cumcount().add(1)*sign


def _groups(bars, tf):
    idx = _utc(bars.index)
    if tf == "1M":
        ordinals = idx.tz_localize(None).to_period("M").asi8
        return np.cumsum(np.r_[False, np.diff(ordinals) != 1]) if len(idx) else np.array([])
    return np.cumsum(np.r_[False, (idx[1:] - idx[:-1]) != pd.Timedelta(seconds=FIXED[tf])]) if len(idx) else np.array([])


class _Output:
    def __init__(self, timeframe, index, sampled):
        self.timeframe, self.index, self.sampled = timeframe, index, sampled
        self.values, self.meta = {}, {}

    def add(self, family, params, value, ref=None, note=None):
        key = f"F_{self.timeframe}__{family}__{params}"
        if key in self.values:
            raise ValueError(f"duplicate feature {key}")
        if not isinstance(value, pd.Series):
            value = pd.Series(value, index=self.index)
        values = value.reindex(self.sampled).to_numpy(dtype=np.float32, na_value=np.nan, copy=True)
        values[~np.isfinite(values)] = np.nan
        self.values[key] = values
        self.meta[key] = {"feature_id": key, "family": family, "timeframe": self.timeframe,
                          "params": params, "definition_ref": ref or "F-"+family.replace("_","-")}
        if note:
            self.meta[key]["note"] = note


def _segment(bars, timeframe, context, sampled):
    out = _Output(timeframe, bars.index, sampled)
    add = out.add
    op, hi, lo, cl, vo = (bars[k].astype(float) for k in REQUIRED)
    missing = pd.Series(np.nan, index=bars.index)
    def field(name):
        return bars.get(name, missing).astype(float)
    def optional(name, params, src, ref=None):
        add(name, params, field(src), ref)
    qo, buy = field("quote_volume"), field("taker_buy_volume")
    delta = 2*buy-vo
    tr = pd.concat([hi-lo, (hi-cl.shift()).abs(), (lo-cl.shift()).abs()],axis=1).max(axis=1)
    logr = np.log(cl.where(cl>0)).diff()
    typ, ran = (hi+lo+cl)/3, hi-lo
    body = cl-op
    upper_wick = hi-pd.concat([op,cl],axis=1).max(axis=1)
    lower_wick = pd.concat([op,cl],axis=1).min(axis=1)-lo
    for n in (10,20,25,40,50,100,200,400):
        sma = cl.rolling(n).mean()
        ema = _smooth(cl,n)
        for label, average in (("SMA",sma),("EMA",ema)):
            add(label,f"n{n}",average)
            add(label+"_DIST",f"n{n}",_safe(cl,average)-1,"F-"+label)
        add("MA_SLOPE",f"sma{n}_lag1",sma.pct_change(fill_method=None))
    for n in (5,10,20):
        add("ROC",f"n{n}",100*cl.pct_change(n,fill_method=None))
        tp_sma = typ.rolling(n).mean()
        range_sma = ran.rolling(n).mean()
        add("KELTNER",f"original_n{n}",_safe(cl-tp_sma,range_sma))
    for n in (10,20,40):
        mean, sd = cl.rolling(n).mean(), cl.rolling(n).std(ddof=0)
        hh,ll=hi.rolling(n).max(),lo.rolling(n).min()
        add("DONCHIAN_UPPER",f"n{n}",hh,"F-DONCHIAN")
        add("DONCHIAN_LOWER",f"n{n}",ll,"F-DONCHIAN")
        add("STRUCT_CORRIDOR",f"donchian{n}",_safe(cl-ll,hh-ll))
        for k in (1,2,4):
            add("BOLLINGER",f"pctb_n{n}_k{k}",_safe(cl-mean+k*sd,2*k*sd))
            add("BOLLINGER_WIDTH",f"n{n}_k{k}",_safe(2*k*sd,mean),"F-BOLLINGER")
        # Mean absolute deviation around the current window's own average.
        mad = pd.Series(_rolling_mad(typ.values, n), index=bars.index)
        add("CCI",f"n{n}",_safe(typ-typ.rolling(n).mean(),.015*mad).mask(mad.eq(0),0))
        weights = np.arange(1,n+1,dtype=float)
        def weighted(series, weights):
            length = len(weights)
            sm = series.rolling(length).sum()
            # Weighted sum via recurrence, computed segmentwise by convolution.
            x = np.nan_to_num(series.to_numpy(dtype=float),nan=0.)
            if len(x) < length:
                return pd.Series(np.nan,index=series.index)
            val = np.r_[np.full(length-1,np.nan),np.convolve(x,weights[::-1],mode="valid")]/weights.sum()
            return pd.Series(val,index=series.index).where(sm.notna())
        lin = 2*weighted(cl,weights[:n//2])-weighted(cl,weights)
        add("HMA",f"n{n}",weighted(lin,np.arange(1,int(np.sqrt(n))+1,dtype=float)))
    price_change=cl.diff()
    gains,losses=price_change.clip(lower=0),(-price_change).clip(lower=0)
    atr14=_smooth(tr,14,wilder=True)
    for n in (7,14,28):
        atr=_smooth(tr,n,wilder=True)
        add("ATR",f"n{n}",atr)
        add("ATR_REL",f"n{n}",_safe(atr,cl),"F-ATR")
        g,l=_smooth(gains,n,wilder=True),_smooth(losses,n,wilder=True)
        add("RSI",f"n{n}",_safe(100*g,g+l).mask((g+l).eq(0),50))
        hh,ll = hi.rolling(n).max(),lo.rolling(n).min()
        add("WILLIAMS_R",f"n{n}",_safe(-100*(hh-cl),hh-ll))
        raw=_safe(100*(cl-ll),hh-ll)
        smooth_k={7:2,14:3,28:6}[n]
        add("STOCH",f"k{n}_s{smooth_k}",raw.rolling(smooth_k).mean())
        flow=typ*vo
        up=flow.where(typ.diff()>0,0.).where(typ.diff().notna()).rolling(n).sum()
        down=flow.where(typ.diff()<0,0.).where(typ.diff().notna()).rolling(n).sum()
        add("MFI",f"n{n}",_safe(100*up,up+down).mask((up+down).eq(0),50))
        x,y=hi.diff(),-lo.diff()
        plus=x.where((x>y)&(x>0),0.).where(x.notna())
        minus=y.where((y>x)&(y>0),0.).where(y.notna())
        # Wilder DM seed: first n-1 changes, then first recurrence at n.
        def wdm(z):
            z=z.copy()
            if len(z)>n:
                z.iloc[n]=(z.iloc[1:n].sum()*(1-1/n)+z.iloc[n])/n
                z.iloc[:n]=np.nan
            else:
                z[:]=np.nan
            return z.ewm(alpha=1/n,adjust=False).mean()
        pos,neg=wdm(plus),wdm(minus)
        dx=_safe(100*(pos-neg).abs(),pos+neg).mask((pos+neg).eq(0),0)
        add("ADX",f"n{n}",_smooth(dx,n,wilder=True))
    for n in (10,11,21,42):
        mf=_safe(2*cl-hi-lo,ran).mask(ran.eq(0),0.)
        add("CMF",f"n{n}",_safe((mf*vo).rolling(n).sum(),vo.rolling(n).sum()))
    for a,b,s in ((6,13,4),(12,26,9),(24,52,18)):
        line=_smooth(cl,a)-_smooth(cl,b)
        add("MACD",f"{a}_{b}_{s}",line-_smooth(line,s))
    for a,b,c in ((4,13,26),(9,26,52),(18,52,104)):
        def mid(n):
            return (hi.rolling(n).max()+lo.rolling(n).min())/2
        ten,kij=mid(a),mid(b)
        add("ICHIMOKU",f"conversion_base_{a}_{b}",ten-kij)
        add("ICHIMOKU_CLOUD",f"{a}_{b}_{c}",((ten+kij)/2-mid(c)).shift(b),"F-ICHIMOKU")
    add("OBV","segment",np.sign(price_change).fillna(0).mul(vo).cumsum())
    add("CVD","segment_base",delta.cumsum(skipna=False))
    add("TRADE_DELTA","base",delta,"F-CVD")
    add("DERIV_TAKER_SHARE","base",_safe(buy,vo))
    add("CANDLE_INSIDE","strict",((hi<hi.shift())&(lo>lo.shift())).astype(float).where(hi.shift().notna()))
    prev_cl,prev_op=cl.shift(),op.shift()
    engulf_up=(prev_cl<prev_op)&(cl>=op)&(((cl>=prev_op)&(op<prev_cl))|((cl>prev_op)&(op<=prev_cl)))
    engulf_dn=(prev_cl>prev_op)&(cl<=op)&(((cl<=prev_op)&(op>prev_cl))|((cl<prev_op)&(op>=prev_cl)))
    add("CANDLE_ENGULF","body", (engulf_up.astype(int)-engulf_dn.astype(int)).where(prev_cl.notna()))
    for label,values in (("BODY",body),("UPPER_WICK",upper_wick),("LOWER_WICK",lower_wick)):
        add("CANDLE_"+label,"range",_safe(values,ran),"F-CANDLE-PIN","Continuous geometry")
    add("CANDLE_RUN","signed",_runs(np.sign(body)),"owner:momentum")
    add("STRUCT_FVG","signed_gap",((lo-hi.shift(2)).clip(lower=0)-(lo.shift(2)-hi).clip(lower=0))/cl)
    ha=(op+hi+lo+cl)/4
    ha_open=ha.shift().copy()
    if len(ha_open):
        ha_open.iloc[0]=op.iloc[0]
    add("STRUCT_HA","signed_body",ha-ha_open.ewm(alpha=.5,adjust=False).mean())
    _more(out,bars,timeframe,context,atr14)
    return pd.DataFrame(out.values,index=sampled),out.meta


@njit
def _rolling_mad(arr, n):
    dest=np.full(len(arr),np.nan)
    for i in range(n-1,len(arr)):
        window=arr[i-n+1:i+1]
        dest[i]=np.abs(window-window.mean()).mean()
    return dest


@njit
def _trend_indicators(cl, hi, lo, norm, n, mult):
    """Supertrend, Fisher transform, SAR and Kaufman adaptation."""
    m=len(cl)
    ans=np.full((m,4),np.nan)
    up=down=last_st=np.nan
    fv=ff=0.
    rising=True
    ep=stop=af=np.nan
    kama=np.nan
    for i in range(m):
        if np.isfinite(norm[i]):
            basic_hi=(hi[i]+lo[i])*.5+mult*norm[i]
            basic_lo=(hi[i]+lo[i])*.5-mult*norm[i]
            if not np.isfinite(up):
                up,down=basic_hi,basic_lo
                last_st=up
            else:
                was_upper=last_st==up
                if basic_hi<up or cl[i-1]>up:
                    up=basic_hi
                if basic_lo>down or cl[i-1]<down:
                    down=basic_lo
                if was_upper:
                    last_st=down if cl[i]>up else up
                else:
                    last_st=up if cl[i]<down else down
            ans[i,0]=last_st
        if i>=n-1:
            p=(hi[i-n+1:i+1]+lo[i-n+1:i+1])*.5
            h,l=p.max(),p.min()
            z=2*((p[-1]-l)/(h-l)-.5) if h!=l else 0.
            fv=.33*z+.67*fv
            if fv>.99: fv=.999
            if fv<-.99: fv=-.999
            ff=.5*np.log((1+fv)/(1-fv))+.5*ff
            ans[i,1]=ff
        step=.02*(n/10.)
        cap=.2*(n/10.)
        if i==1:
            rising=cl[1]>=cl[0]
            ep=max(hi[0],hi[1]) if rising else min(lo[0],lo[1])
            stop=min(lo[0],lo[1]) if rising else max(hi[0],hi[1])
            af=step
        elif i>=2:
            candidate=stop+af*(ep-stop)
            if rising:
                candidate=min(candidate,lo[i-1],lo[i-2])
                if lo[i]<=candidate:
                    rising,stop,ep,af=False,ep,lo[i],step
                else:
                    stop=candidate
                    if hi[i]>ep:
                        ep,af=hi[i],min(cap,af+step)
            else:
                candidate=max(candidate,hi[i-1],hi[i-2])
                if hi[i]>=candidate:
                    rising,stop,ep,af=True,ep,hi[i],step
                else:
                    stop=candidate
                    if lo[i]<ep:
                        ep,af=lo[i],min(cap,af+step)
        ans[i,2]=stop
        if i==n-1:
            kama=cl[:n].mean()
        if i>=n:
            path=np.abs(np.diff(cl[i-n:i+1])).sum()
            er=abs(cl[i]-cl[i-n])/path if path>0 else 0.
            fast,slow=2./(2*n/10+1),2./(30*n/10+1)
            sc=(slow+er*(fast-slow))**2
            kama+=sc*(cl[i]-kama)
        ans[i,3]=kama
    return ans


@njit
def _swing_state(cl,vo,qo,hi,lo,cut,atr_mode):
    """Confirmed directional changes, using close price on both legs.

    Pending pivots are exposed only after confirmation. The current running
    extreme, unlike a confirmed extremum, may update on the current bar.
    """
    m=len(cl)
    res=np.full((m,16),np.nan)
    if not m:
        return res
    direction=0
    mx=mn=cl[0]
    ih=il=0
    pivot=0
    peak=0
    last_h=last_l=prev_h=prev_l=np.nan
    last_hi=last_li=prev_hi=prev_li=-1
    sw_count=0
    mean_size=mean_age=0.
    cumv=np.zeros(m+1)
    cumq=np.zeros(m+1)
    for i in range(m):
        cumv[i+1]=cumv[i]+vo[i]
        cumq[i+1]=cumq[i]+qo[i]
    for i in range(m):
        cv=cl[i]
        if not np.isfinite(cut[i]) or cut[i]<=0:
            pivot=peak=ih=il=i
            mx=mn=cv
            continue
        new_peak=-1
        if direction==0:
            if cv>mx:
                mx,ih=cv,i
            if cv<mn:
                mn,il=cv,i
            if cv-mn >= (cut[il] if atr_mode else mn*cut[i]):
                direction=1
                pivot,peak=il,i
                last_l,last_li=mn,il
            elif mx-cv >= (cut[ih] if atr_mode else mx*cut[i]):
                direction=-1
                pivot,peak=ih,i
                last_h,last_hi=mx,ih
            else:
                continue
        elif direction*(cv-cl[peak])>0:
            peak=i
        elif direction*(cl[peak]-cv)>=(cut[peak] if atr_mode else cl[peak]*cut[i]):
            new_peak=peak
            sw_count+=1
            size=abs(cl[peak]/cl[pivot]-1)
            mean_size+=(size-mean_size)/sw_count
            age=peak-pivot
            mean_age+=(age-mean_age)/sw_count
            if direction>0:
                prev_h,prev_hi=last_h,last_hi
                last_h,last_hi=cl[peak],peak
            else:
                prev_l,prev_li=last_l,last_li
                last_l,last_li=cl[peak],peak
            pivot,peak=peak,i
            direction=-direction
        size=abs(cl[peak]/cl[pivot]-1)
        pull=abs(cv/cl[peak]-1)
        impulse=peak-pivot
        dur=i-peak
        res[i,0]=direction
        res[i,1]=size
        res[i,2]=i-pivot
        res[i,3]=abs(cv-cl[peak])/abs(cl[peak]-cl[pivot]) if cl[peak]!=cl[pivot] else np.nan
        if impulse>0:
            res[i,4]=dur/impulse
        if impulse>0 and dur>0 and size>0:
            res[i,5]=(pull/dur)/(size/impulse)
            v_imp=(cumv[peak+1]-cumv[pivot+1])/impulse
            v_pull=(cumv[i+1]-cumv[peak+1])/dur
            if v_imp>0:
                res[i,6]=v_pull/v_imp
        if mean_size>0:
            res[i,7]=size/mean_size
        if mean_age>0:
            res[i,8]=(i-pivot)/mean_age
        if prev_hi>=0 and prev_li>=0:
            res[i,9]=1 if last_h>prev_h and last_l>prev_l else (-1 if last_h<prev_h and last_l<prev_l else 0)
        if last_hi>=0:
            v=cumv[i+1]-cumv[last_hi]
            if v>0: res[i,10]=(cumq[i+1]-cumq[last_hi])/v
        if last_li>=0:
            v=cumv[i+1]-cumv[last_li]
            if v>0: res[i,11]=(cumq[i+1]-cumq[last_li])/v
        res[i,12],res[i,13]=last_h,last_l
        if prev_hi>=0 and last_hi>prev_hi:
            res[i,14]=last_h+(last_h-prev_h)*(i-last_hi)/(last_hi-prev_hi)
        if prev_li>=0 and last_li>prev_li:
            res[i,15]=last_l+(last_l-prev_l)*(i-last_li)/(last_li-prev_li)
    return res


def _calendar_keys(index, period):
    # Prior-period maps and anchored sums use bar-open dates. For a close
    # at midnight this assigns the final bar to its actual trading day.
    start=(index-pd.Timedelta(1,"ns")).tz_localize(None)
    return start.to_period(period)


def _calendar(out,bars,atr,tf):
    idx=bars.index
    cl,hi,lo,vo=(bars[k] for k in ("close","high","low","volume"))
    quote=bars.get("quote_volume",pd.Series(np.nan,index=idx))
    for label,period in (("day","D"),("week","W-SUN"),("month","M"),("quarter","Q"),("year","Y")):
        groups=_calendar_keys(idx,period)
        decision_period=idx.tz_localize(None).to_period(period)
        per=bars.groupby(groups).agg({"open":"first","high":"max","low":"min","close":"last"})
        # Refuse partial period at data start or after a gap, and frames wider
        # than the requested period. Each segment has gap-free native bars.
        if len(idx):
            if tf=="1M":
                first_start=(idx[0].tz_localize(None).to_period("M")-1).start_time
            else:
                first_start=(idx[0]-pd.Timedelta(seconds=FIXED[tf])).tz_localize(None)
            valid_anchor=first_start<=groups[0].start_time
        else:
            valid_anchor=False
        frame_width=FIXED.get(tf,28*86400)
        fits=frame_width<= {"day":86400,"week":604800,"month":28*86400,
                            "quarter":89*86400,"year":365*86400}[label]
        # A weekly bar straddles most calendar month/year boundaries.
        if tf=="1w" and label in ("month","quarter","year"):
            fits=False
        def source(field):
            vals=pd.Series((decision_period-1).map(per[field]),index=idx,dtype=float)
            if len(groups) and not valid_anchor:
                vals=vals.where((decision_period-1)!=groups[0])
            return vals if fits else vals*np.nan
        for field in ("high","low","open"):
            level=source(field)
            out.add("STRUCT_PERIOD",f"prev_{label}_{field}_atr",_safe(cl-level,atr))
            if field in ("high","low"):
                cross=hi.gt(level)&cl.le(level) if field=="high" else lo.lt(level)&cl.ge(level)
                out.add("LIQ_SWEEP",f"same_bar_prev_{label}_{field}",
                        cross.astype(float).where(level.notna()),"owner:sweep")
                times=pd.Series(np.arange(len(idx)),index=idx)
                last=times.where(cross).groupby(groups).ffill()
                out.add("SWEEP_AGE",f"prev_{label}_{field}",times-last,"owner:sweep")
        prev_h,prev_l,prev_c=source("high"),source("low"),source("close")
        pivot=(prev_h+prev_l+prev_c)/3
        out.add("STRUCT_PIVOTS",f"classic_{label}_p",_safe(cl-pivot,atr))
        out.add("STRUCT_PIVOTS",f"classic_{label}_r1",_safe(cl-(2*pivot-prev_l),atr))
        out.add("STRUCT_PIVOTS",f"classic_{label}_s1",_safe(cl-(2*pivot-prev_h),atr))
        av=_safe(quote.groupby(groups).cumsum(skipna=False),vo.groupby(groups).cumsum(skipna=False))
        if not valid_anchor and len(groups):
            av=av.where(groups!=groups[0])
        if not fits:
            av=av*np.nan
        out.add("ANCHORED_VWAP",f"{label}_utc",av)
        if label=="day":
            out.add("VWAP","day_utc_distance_atr",_safe(cl-av,atr))
            sq=bars.get("price_squared_volume",pd.Series(np.nan,index=idx))
            var=_safe(sq.groupby(groups).cumsum(skipna=False),
                      vo.groupby(groups).cumsum(skipna=False))-av**2
            out.add("VWAP_BANDS","day_trade_z",_safe(cl-av,np.sqrt(var.clip(lower=0))))
            out.add("STRUCT_PD","prev_day",_safe(cl-prev_l,prev_h-prev_l))
        if label in ("day","week"):
            # Exact execution-price profile from DATA, if supplied. Bar volume
            # at HLC3 is not a substitute for execution counts in price bins.
            for edge in ("poc","vah","val"):
                col=bars.get(f"profile_{label}_{edge}",pd.Series(np.nan,index=idx))
                out.add("VOLUME_PROFILE",f"{label}_{edge}_atr",_safe(cl-col,atr),
                        note="Requires native point-in-time price-bin profile")


def _more(out,bars,tf,context,atr):
    add=out.add
    cl,op,hi,lo,vo=(bars[k].astype(float) for k in ("close","open","high","low","volume"))
    idx=bars.index
    nan=pd.Series(np.nan,index=idx)
    def field(name):
        return bars.get(name,nan).astype(float)
    qo,buy,trades=field("quote_volume"),field("taker_buy_volume"),field("trades")
    delta=2*buy-vo
    ret=np.log(cl).diff()
    ran=hi-lo
    tr=pd.concat([ran,(hi-cl.shift()).abs(),(lo-cl.shift()).abs()],axis=1).max(axis=1)
    for n in (5,10,20):
        norm=_smooth(tr,n,wilder=True)
        mat=_trend_indicators(cl.values,hi.values,lo.values,norm.values,n,3*n/10)
        for j,(name,ref) in enumerate((("SUPERTREND","F-SUPERTREND"),("FISHER","F-FISHER"),
                                        ("STRUCT_SAR","F-STRUCT-SAR"),("KAMA","F-KAMA"))):
            add(name,f"n{n}",mat[:,j],ref)
    # The following scales are explicit analysis branches using the sourced
    # ATR-14 clock, where a catalogue family has no numeric standard.
    for n in (7,14,28):
        param=f"atrclock_n{n}"
        gross=ret.rolling(n).sum()
        vol=np.sqrt(ret.pow(2).rolling(n).sum())
        add("REALIZED_VOL",param,vol)
        add("RV_TERM",param,_safe(vol,np.sqrt(ret.pow(2).rolling(2*n).sum()/2)))
        add("ROLLING_SKEW",param,ret.rolling(n).skew())
        add("ROLLING_KURTOSIS",param,ret.rolling(n).kurt())
        add("ROLLING_ACF",param+"_lag1",ret.rolling(n-1).corr(ret.shift()))
        add("VOLUME_MEDIAN",param,_safe(vo,vo.shift().rolling(n).median()))
        add("EFFICIENCY_RATIO",param,_safe(cl.diff(n).abs(),cl.diff().abs().rolling(n).sum()))
        add("VOL_PERCENTILE",param,(vol.rolling(n+1).rank(pct=False)-1)/n)
        add("HHLL_STATE",param,
            (np.sign(hi.rolling(n).max()-hi.shift(n).rolling(n).max())
             +np.sign(lo.rolling(n).min()-lo.shift(n).rolling(n).min()))/2)
        add("ABSORPTION",param+"_quote_imbalance",_safe((2*field("taker_buy_quote")-qo).rolling(n).sum().abs(),
                                                           qo.rolling(n).sum()))
        add("DELTA_DIVERGENCE",param,np.sign(gross)-np.sign(delta.rolling(n).sum()))
        add("VELOCITY",param,gross/n,"owner:momentum")
        add("ACCELERATION",param,(gross-gross.shift(n))/(n*n),"owner:momentum")
        add("RANGE_COMPRESSION",param,_safe(ran,ran.shift().rolling(n).mean()),"owner:momentum")
        add("TRADE_COUNT_BURST",param,_safe(trades,trades.shift().rolling(n).median()),"owner:flow")
        add("PRICE_MOMENTUM_DIVERGENCE",param,np.sign(gross)-np.sign(gross.diff(n)),"owner:momentum")
        add("FLOW_ABSORPTION",param,_safe(_safe(vo,vo.shift().rolling(n).mean()),
                                         _safe(ran,ran.shift().rolling(n).mean())),"owner:flow")
        oi=field("open_interest")
        oc=oi.pct_change(n,fill_method=None)
        add("DERIV_OI_CHANGE",param,oc)
        add("DERIV_OI_PRICE_DIVERGENCE",param,np.sign(gross)-np.sign(oc))
        add("OI_PRICE_QUADRANT",param,np.sign(gross)*2+np.sign(oc),"owner:derivatives")
        if tf=="1d":
            illiq=_safe(cl.pct_change(fill_method=None).abs(),qo).rolling(n).mean()
        else:
            illiq=nan
        add("AMIHUD",param,illiq,note="Daily quote-volume branch")
    _calendar(out,bars,atr,tf)
    for name in ("hour","weekday"):
        add("TIME_"+name.upper(),"utc",getattr(idx,name))
    minutes=idx.hour*60+idx.minute+idx.second/60
    add("FUNDING_CLOCK","fixed_000816",480-(minutes%480),"owner:fixed-funding-clock")
    for label,zone,minute in (("tokyo","Asia/Tokyo",540),("london","Europe/London",480),
                              ("new_york","America/New_York",570)):
        local=idx.tz_convert(zone)
        # Clock effects are available on every crypto day. Session/trading
        # holidays are separate optional inputs below.
        elapsed=(local.hour*60+local.minute-minute)%1440
        add("LOCAL_OPEN_CLOCK",label,elapsed,"owner:session-clock","Local time-of-day proxy")
    bound=pd.Series(np.arange(len(idx)),index=idx)
    for n in (12,25,50):
        h=hi.rolling(n+1).apply(lambda x: np.argmax(x[::-1]),raw=True)
        l=lo.rolling(n+1).apply(lambda x: np.argmin(x[::-1]),raw=True)
        add("STRUCT_AROON",f"n{n}",100*(l-h)/n)
    for mode,cuts in (("pct",(.003,.006,.01,.02,.04,.08)),("atr",(.5,1.,2.))):
        for val in cuts:
            threshold=np.full(len(idx),val) if mode=="pct" else atr.values*val
            sw=_swing_state(cl.values,vo.values,qo.values,hi.values,lo.values,threshold,mode=="atr")
            param=f"{mode}{val:g}"
            cols=("DIRECTION","SIZE","AGE","PULLBACK_DEPTH","PULLBACK_DURATION","PULLBACK_SPEED",
                  "PULLBACK_VOLUME","SIZE_TO_PRIOR_MEAN","AGE_TO_PRIOR_MEAN","HHLL",
                  "VWAP_HIGH","VWAP_LOW","HIGH","LOW","HIGH_LINE","LOW_LINE")
            for i,key in enumerate(cols):
                add("SWING_"+key,param,sw[:,i],"F-ANCHORED-VWAP" if 10<=i<=11 else "F-STRUCT-SWINGS")
            last_high=pd.Series(sw[:,12],index=idx)
            last_low=pd.Series(sw[:,13],index=idx)
            trend=pd.Series(sw[:,9],index=idx).shift()
            cross_h=cl.gt(last_high.shift()) & cl.shift().le(last_high.shift())
            cross_l=cl.lt(last_low.shift()) & cl.shift().ge(last_low.shift())
            for label,up,down in (("STRUCT_BOS",trend>0,trend<0),("STRUCT_CHOCH",trend<0,trend>0)):
                add(label,param,((cross_h&up).astype(float)-(cross_l&down).astype(float)).where(trend.notna()))
            for j,ratio in enumerate((.236,.382,.618,1.)):
                lvl=np.where(sw[:,0]>0,last_high-ratio*(last_high-last_low),
                             last_low+ratio*(last_high-last_low))
                add("STRUCT_FIB",f"{param}_r{ratio:g}",_safe(cl-lvl,atr))
            size=pd.Series(sw[:,3],index=idx)
            add("PULLBACK_DECELERATION",param,-size.diff().diff(),"owner:H2")
            for side,line in (("high",sw[:,14]),("low",sw[:,15])):
                touches=(hi>=line)&(lo<=line)
                reset=(last_high if side=="high" else last_low).ne(
                    (last_high if side=="high" else last_low).shift()).cumsum()
                add("TRENDLINE_TOUCHES",f"{param}_{side}",touches.groupby(reset).cumsum().where(np.isfinite(line)),
                    "owner:trend-lines")
    _native_and_context(out,bars,context,atr)
    _distribution_features(out,bars,atr)


@njit
def _higuchi(x, sample, n, kmax):
    """Rolling lag/distance sums with each offset's actual subsample size."""
    m=len(sample)
    lengths=np.zeros((m,kmax))
    for k in range(1,kmax+1):
        sums=np.zeros(k)
        p=0
        for i in range(len(x)):
            if i>=k:
                sums[i%k]+=abs(x[i]-x[i-k])
            if i>=n:
                old=i-n+k
                sums[old%k]-=abs(x[old]-x[old-k])
            if p<m and i==sample[p]:
                if i>=n-1:
                    first=i-n+1
                    total=0.
                    for j in range(k):
                        count=(n-1-j)//k
                        total+=sums[(first+j)%k]/count
                    lengths[p,k-1]=total*(n-1)/(k**3)
                p+=1
                if p==m:
                    break
    log_k=-np.log(np.arange(1,kmax+1,dtype=np.float64))
    centered=log_k-log_k.mean()
    den=(centered*centered).sum()
    out=np.full(m,np.nan)
    for p in range(m):
        if np.all(lengths[p]>0):
            out[p]=(centered*np.log(lengths[p])).sum()/den
    return out


@njit
def _hurst(x, sample, n):
    out=np.full(len(sample),np.nan)
    for p,i in enumerate(sample):
        if i<n:  # x[0] is the first undefined log return.
            continue
        offset=i-n+1
        blocks=4
        sx=sy=sxx=sxy=0.
        used=0
        while blocks<=n:
            ratios=0.
            valid=0
            for j in range(offset,i+1,blocks):
                block=x[j:j+blocks]
                avg=block.mean()
                peak=-np.inf
                bottom=np.inf
                acc=ssq=0.
                for a in range(blocks):
                    d=block[a]-avg
                    ssq+=d*d
                    acc+=d
                    peak=max(peak,acc)
                    bottom=min(bottom,acc)
                if ssq>0 and peak>bottom:
                    ratios+=(peak-bottom)/np.sqrt(ssq/(blocks-1))
                    valid+=1
            if valid:
                lx=np.log(blocks)
                ly=np.log(ratios/valid)
                sx+=lx
                sy+=ly
                sxx+=lx*lx
                sxy+=lx*ly
                used+=1
            blocks*=2
        if used>=2:
            out[p]=(sxy-sx*sy/used)/(sxx-sx*sx/used)
    return out


@njit
def _entropy(x,n,m,tau):
    choices=1
    for j in range(2,m+1):
        choices*=j
    span=(m-1)*tau
    window=n-span
    counts=np.zeros(choices,np.int64)
    codes=np.zeros(window,np.int64)
    ties=np.zeros(window,np.int64)
    sums=0.
    tie_count=0
    vals=np.full((len(x),2),np.nan)
    for i in range(span,len(x)):
        code=0
        tied=0
        for a in range(m):
            v=x[i-span+a*tau]
            below=0
            for b in range(a+1,m):
                w=x[i-span+b*tau]
                below+=int(w<v)
                if w==v:
                    tied=1
            code=code*(m-a)+below
        slot=(i-span)%window
        if i-span>=window:
            old=codes[slot]
            c=counts[old]
            sums-=c*np.log(c)
            counts[old]-=1
            if c>1:
                sums+=(c-1)*np.log(c-1)
            tie_count-=ties[slot]
        c=counts[code]
        if c:
            sums-=c*np.log(c)
        counts[code]+=1
        sums+=(c+1)*np.log(c+1)
        codes[slot]=code
        ties[slot]=tied
        tie_count+=tied
        if i>=n-1:
            vals[i,0]=max(0.,np.log(window)-sums/window)/np.log(2.)
            vals[i,1]=tie_count/window
    return vals


@njit
def _qml(z,variance,params):
    omega,alpha,beta=params
    h=variance
    grad=np.zeros(3)
    deriv=np.zeros(3)
    cost=0.
    for i in range(len(z)):
        shock=z[i]*z[i]
        if h<=0 or not np.isfinite(h):
            return 1e30,np.zeros(3),np.nan
        cost+=(np.log(h)+shock/h)*.5
        grad+=deriv*(.5/h)*(1-shock/h)
        deriv[0]=1+beta*deriv[0]
        deriv[1]=shock+beta*deriv[1]
        deriv[2]=h+beta*deriv[2]
        h=omega+alpha*shock+beta*h
    return cost/len(z),grad/len(z),h


@njit
def _propagate_forecast(x,h,omega,alpha,beta):
    out=np.empty(len(x))
    out[0]=np.sqrt(h)
    for i in range(1,len(x)):
        h=omega+alpha*x[i]*x[i]+beta*h
        out[i]=np.sqrt(h)
    return out


def _garch(returns,index,n):
    from scipy.optimize import minimize
    out=np.full(len(index),np.nan)
    age=np.full(len(index),np.nan)
    if len(index)<=n:
        return out,age
    months=(index-pd.Timedelta(1,"ns")).tz_localize(None).to_period("M").asi8
    cuts=np.flatnonzero(months[1:]!=months[:-1])+1
    starts=np.r_[n,cuts[cuts>n]]
    for start,end in zip(starts,np.r_[starts[1:],len(index)]):
        window=returns[start-n+1:start+1]
        variance=window.var()
        if not np.isfinite(variance) or variance<=0:
            continue
        z=window/np.sqrt(variance)
        def loss(theta):
            val,g,_=_qml(z,1.,theta)
            return val,g
        constraint={"type":"ineq","fun":lambda t:1.-1e-8-t[1]-t[2],
                    "jac":lambda t:np.array([0.,-1.,-1.])}
        fit=minimize(loss,[.05,.07,.88],jac=True,method="SLSQP",
                     bounds=[(1e-12,None),(0.,1.),(0.,1.)],constraints=[constraint],
                     options={"maxiter":100,"ftol":1e-8})
        omega,alpha,beta=fit.x
        if not fit.success or not np.isfinite(fit.x).all() or alpha+beta>=1 or omega<=0:
            continue
        _,_,h=_qml(z,1.,fit.x)
        if np.isfinite(h) and h>0:
            out[start:end]=_propagate_forecast(returns[start:end],h*variance,omega*variance,alpha,beta)
            age[start:end]=np.arange(end-start)
    return out,age


@njit
def _volume_buckets(vol,buy,capacities,months,k):
    vals=np.full(len(vol),np.nan)
    ring=np.zeros(k)
    used=cursor=0
    filled=side=balance_sum=0.
    for i in range(len(vol)):
        capacity=capacities[i]
        if (i==0 or months[i]!=months[i-1] or not np.isfinite(capacity)
            or capacity<=0 or not np.isfinite(buy[i]) or buy[i]<0 or buy[i]>vol[i]):
            filled=side=balance_sum=0.
            used=cursor=0
            if not np.isfinite(capacity) or capacity<=0 or not np.isfinite(buy[i]) or buy[i]<0 or buy[i]>vol[i]:
                continue
        left=vol[i]
        pct=buy[i]/left if left>0 else 0.
        while left>0:
            gap=capacity-filled
            take=min(left,gap)
            filled+=take
            side+=take*(2*pct-1)
            left-=take
            if take==gap:
                normalized=abs(side/capacity)
                if used>=k:
                    balance_sum-=ring[cursor]
                else:
                    used+=1
                ring[cursor]=normalized
                balance_sum+=normalized
                cursor=(cursor+1)%k
                filled=side=0.
                if left>=k*capacity:
                    # The next k full homogeneous buckets replace the ring.
                    whole=int(np.floor(left/capacity))
                    ring[:]=abs(2*pct-1)
                    balance_sum=k*abs(2*pct-1)
                    used=k
                    cursor=(cursor+whole)%k
                    left=max(0.,left-whole*capacity)
            else:
                break
        if used==k:
            vals[i]=max(0.,min(1.,balance_sum/k))
    return vals


def _profile_snapshot(prices,volumes,width,fraction):
    if not np.isfinite(width) or width<=0:
        return (np.nan,)*4
    mask=volumes>0
    if not mask.any():
        return (np.nan,)*4
    bins=np.floor(prices[mask]/width).astype(np.int64)
    labels,inverse=np.unique(bins,return_inverse=True)
    weights=np.bincount(inverse,weights=volumes[mask])
    total=weights.sum()
    poc=int(np.argmax(weights))
    both=int(labels[poc])
    left=right=both
    low,high=poc-1,poc+1
    accumulated=weights[poc]
    while accumulated<fraction*total and (low>=0 or high<len(labels)):
        # Empty intervals cost no volume. If both immediate edges are empty
        # expand toward the POC-nearest empty bin (upper wins ties) until a
        # positive neighbor appears. Jump across stretches with no mass.
        lv=weights[low] if low>=0 and labels[low]==left-1 else 0.
        hv=weights[high] if high<len(labels) and labels[high]==right+1 else 0.
        if lv==0 and hv==0:
            if low<0:
                right=int(labels[high])-1
            elif high==len(labels):
                left=int(labels[low])+1
            else:
                a=both-int(labels[low])-1
                b=int(labels[high])-both-1
                dist=min(a,b)
                if b<=a:
                    right=both+dist
                    left=min(left,both-max(0,dist-1))
                else:
                    left=both-dist
                    right=max(right,both+dist)
            continue
        choose_upper=(hv>lv or (hv==lv and right+1-both<=both-(left-1)))
        extra=hv if choose_upper else lv
        if accumulated+extra>fraction*total:
            break
        accumulated+=extra
        if choose_upper:
            right=int(labels[high])
            high+=1
        else:
            left=int(labels[low])
            low-=1
    return ((both+.5)*width,(right+1)*width,left*width,accumulated/total)


def _prior_profiles(out,bars,atr,tf):
    idx=bars.index
    typ=((bars.high+bars.low+bars.close)/3).to_numpy()
    vol=bars.volume.to_numpy(dtype=float)
    for name,pd_freq in (("day","D"),("week","W-SUN")):
        periods=_calendar_keys(idx,pd_freq)
        codes=periods.asi8
        splits=np.r_[0,np.flatnonzero(codes[1:]!=codes[:-1])+1,len(idx)]
        at=out.sampled.tz_localize(None).to_period(pd_freq).asi8-1
        last_close=bars.close.reindex(out.sampled)
        normalization=atr.reindex(out.sampled)
        fits=FIXED.get(tf,np.inf)<=({"day":86400,"week":604800}[name])
        for scale in (.5,1.,2.):
            for frac in (.35,.70):
                rows={}
                if fits:
                    for i,j in zip(splits[:-1],splits[1:]):
                        if i==0 or i>=j or idx[j-1].tz_localize(None)!=(periods[i]+1).start_time:
                            continue
                        rows[codes[i]]=_profile_snapshot(typ[i:j],vol[i:j],atr.iat[i-1]*scale,frac)
                for col,field in enumerate(("poc","vah","val","achieved")):
                    observation=pd.Series({p:r[col] for p,r in rows.items()},dtype=float).reindex(at).to_numpy()
                    value=pd.Series(observation,index=out.sampled)
                    if field!="achieved":
                        value=_safe(last_close-value,normalization)
                    out.add("VOLUME_PROFILE_BAR",f"prev_{name}_{field}_atrwidth{scale:g}_va{frac:g}",value,
                            "F-VOLUME-PROFILE","Completed prior UTC period; assign each bar's volume to HLC3 bin")


def _distribution_features(out,bars,atr):
    idx=bars.index
    out_idx=out.sampled
    sample=idx.get_indexer(out_idx)
    x=np.log(bars.close.to_numpy(dtype=float))
    ret=np.r_[np.nan,np.diff(x)] if len(x) else np.array([])
    def sampled(v):
        return pd.Series(v,index=out_idx)
    for n,k,m,tau in ((128,5,2,1),(256,10,3,1),(512,20,6,2)):
        lab=f"n{n}"
        out.add("HIGUCHI_FD",f"{lab}_k{k}",sampled(_higuchi(x,sample,n,k)),"F-HIGUCHI-FD",
                "Last N log closes; exact offset-count normalization")
        out.add("HURST_RS",f"{lab}_dyadic4",sampled(_hurst(ret,sample,n)),"F-HURST-RS",
                "Log returns; dyadic block sizes 4 through N, unbiased SD")
        ent=_entropy(x,n,m,tau)
        label=f"{lab}_m{m}_tau{tau}"
        raw=ent[:,0]
        out.add("PERMUTATION_ENTROPY",label+"_normalized",raw/np.log2(math.factorial(m)),
                "F-PERMUTATION-ENTROPY","Stable ties; ordinal patterns over last N log closes")
        out.add("PERMUTATION_ENTROPY",label+"_bits",raw,"F-PERMUTATION-ENTROPY")
        out.add("PERMUTATION_ENTROPY",label+"_bits_per_order",raw/(m-1),"F-PERMUTATION-ENTROPY")
        out.add("PERMUTATION_TIE_SHARE",label,ent[:,1],"F-PERMUTATION-ENTROPY")
        coverage=(n-(m-1)*tau)/math.factorial(m)
        out.add("PERMUTATION_PATTERN_COVERAGE",label,np.where(np.isfinite(raw),coverage,np.nan),
                "F-PERMUTATION-ENTROPY","Available pattern count divided by m factorial")
        if len(idx)>n:
            forecast,age=_garch(ret,idx,n)
        else:
            forecast=age=np.full(len(idx),np.nan)
        out.add("GARCH",f"{lab}_utc_month_qml",forecast,"F-GARCH",
                "Zero-mean Gaussian QML; fit first eligible close and each UTC month; failed fits missing")
        out.add("GARCH_FIT_AGE",f"{lab}_utc_month_qml",age,"F-GARCH")
    tf=out.timeframe
    months=_calendar_keys(idx,"M")
    bounds=months.asi8
    total=bars.volume.groupby(months).sum()
    adv=pd.Series((months-1).map(total).to_numpy(dtype=float),index=idx)/(months-1).days_in_month
    if len(idx):
        if tf=="1M":
            left=(idx[0].tz_localize(None).to_period("M")-1).start_time
        else:
            left=(idx[0]-pd.Timedelta(seconds=FIXED[tf])).tz_localize(None)
        if left>months[0].start_time:
            adv=adv.where((months-1)!=months[0])
    if tf=="1w":
        adv=adv*np.nan
    buy=bars.get("taker_buy_volume",pd.Series(np.nan,index=idx)).to_numpy(dtype=float)
    vol=bars.volume.to_numpy(dtype=float)
    for k in (25,50,100):
        if np.isfinite(buy).any() and adv.notna().any():
            flow=_volume_buckets(vol,buy,(adv/k).to_numpy(dtype=float),bounds,k)
        else:
            flow=np.full(len(idx),np.nan)
        out.add("VPIN",f"bar_prorata_prevmonth_adv_k{k}_n{k}",flow,"F-VPIN",
                "Completed volume buckets; signed bar volume allocated proportionally within each bar")
    _prior_profiles(out,bars,atr,tf)


def _native_and_context(out,bars,ctx,atr):
    add=out.add
    idx=bars.index
    tf=out.timeframe
    cl,op,hi,lo,vo=(bars[k].astype(float) for k in ("close","open","high","low","volume"))
    nan=pd.Series(np.nan,index=idx,dtype=float)
    def field(name):
        return bars.get(name,nan).astype(float)
    quote=field("quote_volume")
    buy=field("taker_buy_volume")
    funding=field("funding_rate")
    if "funding_missing" in bars:
        funding=funding.where(~bars["funding_missing"].astype(bool))
    mark,index=field("mark_price"),field("index_price")
    add("DERIV_BASIS","mark_minus_index",mark-index)
    add("PREMIUM","mark_index_relative",_safe(mark,index)-1,"F-DERIV-BASIS")
    add("DERIV_FUNDING_LEVEL","settled",funding)
    # Funding change must refer to the prior settlement, even if rates were
    # identical. The orchestrator can supply native per-update deltas.
    add("DERIV_FUNDING_CHANGE","settlement",field("funding_change"),
        note="Requires native settlement deltas and comparable interval")
    add("DERIV_LONG_SHORT","native",field("long_short_ratio"))
    bid,ask=field("bid_price"),field("ask_price")
    bs,qs=field("bid_size"),field("ask_size")
    add("DERIV_SPREAD","best_relative",_safe(2*(ask-bid),ask+bid))
    add("DERIV_BOOK_IMBALANCE","best_size",_safe(bs-qs,bs+qs))
    if "book_imbalance" in bars:
        depth=field("book_imbalance")
    else:
        depth=nan
    add("DEPTH_IMBALANCE","native",depth,"F-DERIV-BOOK-IMBALANCE")
    add("OFI","bbo_events",field("bid_flow")-field("ask_flow"),
        note="Aggregated native best-quote updates required")
    for label,field_name,ref,note in (
        ("DERIV_ESTIMATED_LIQ_MAP","estimated_liq_map_mass","F-DERIV-ESTIMATED-LIQ-MAP","Owner leverage and survival scenario required"),
        ("DERIV_ESTIMATED_CLUSTER_DISTANCE","estimated_cluster_distance","F-DERIV-ESTIMATED-CLUSTER-DISTANCE","Identified liquidation-map scenario required"),
        ("DERIV_ESTIMATED_MAX_PAIN","estimated_max_pain_distance","F-DERIV-ESTIMATED-MAX-PAIN","Position objective and scenario required"),
        ("DERIV_FUNDING_SPREAD","funding_rate_spread_per_hour","F-DERIV-FUNDING-SPREAD","Two comparable venues required"),
        ("DERIV_OI_WEIGHTED_FUNDING","oi_weighted_funding","F-DERIV-OI-WEIGHTED-FUNDING","Matched venue rates and OI weights required"),
        ("EXCHANGE_LEADER","exchange_lead_lag","F-EXCHANGE-LEADER","Synchronized cross-venue observations required"),
        ("TIME_MACRO_WINDOW","minutes_to_macro","F-TIME-MACRO-WINDOW","Point-in-time scheduled releases required"),
        ("TIME_TO_FUNDING","minutes_to_published_funding","F-TIME-TO-FUNDING","Historical announced next settlement required"),
        ("TIME_SESSION","session_active","F-TIME-SESSION","Historical exchange holiday calendar required"),
        ("STRUCT_SESSION","prev_session_high","F-STRUCT-SESSION","Prior actual cash-session high required"),
        ("VPIN","vpin_volume_buckets","F-VPIN","Frozen bucket size and complete aggressor buckets required"),
        ("WHALE_ICEBERG_LIKE","same_price_repeat_count","F-WHALE-ICEBERG-LIKE","Native sequential trade pattern required"),
        ("WHALE_LARGE_PRINTS","large_print_percentile","F-WHALE-LARGE-PRINTS","Native print-level strictly prior baseline required"),
        ("WHALE_PRINT_CLUSTERS","large_print_cluster_notional","F-WHALE-PRINT-CLUSTERS","Native clustered print data required"),
        ("GARCH","garch_forecast","F-GARCH","A frozen model-fitting window and refit schedule are required"),
        ("KYLE_LAMBDA","kyle_lambda","F-KYLE-LAMBDA","Signed, timed trades and mid-quote observations required"),
        ("PERMUTATION_ENTROPY","permutation_entropy","F-PERMUTATION-ENTROPY","Requires declared embedding and reference window"),
        ("HIGUCHI_FD","higuchi_fd","F-HIGUCHI-FD","Requires declared estimation window"),
        ("HURST_RS","hurst_rs","F-HURST-RS","Requires specified fit scales and estimation window")
    ):
        add(label,"native",field(field_name),ref,note)
    cross=field("other_venue_price")
    add("EXCHANGE_BASIS","relative",_safe(cl,cross)-1)
    large_buy,large_sell=field("large_buy_volume"),field("large_sell_volume")
    large_share=_safe(large_buy,large_buy+large_sell)
    small_buy,small_sell=buy-large_buy,vo-buy-large_sell
    add("WHALE_BIG_SMALL_SIDE","buy_share_contrast",large_share-_safe(small_buy,small_buy+small_sell))
    add("LARGE_TRADE_BUY_SHARE","base",large_share,"owner:flow")
    large_buy_q,large_sell_q=field("large_trade_buy_notional"),field("large_trade_sell_notional")
    large_share_q=_safe(large_buy_q,large_buy_q+large_sell_q)
    all_buy_q=field("taker_buy_quote")
    small_share_q=_safe(all_buy_q-large_buy_q,quote-large_buy_q-large_sell_q)
    add("LARGE_TRADE_BUY_SHARE","quote",large_share_q,"F-WHALE-LARGE-PRINTS",
        "Buy share of large trade quote notional classified by DATA's strictly prior cutoff")
    add("WHALE_BIG_SMALL_SIDE","quote_imbalance_contrast",
        2*(large_share_q-small_share_q),"F-WHALE-BIG-SMALL-SIDE")
    signed=2*buy-vo
    change=cl.diff()
    for n in (7,14,28):
        xvar=signed.rolling(n).var()
        slope=_safe(change.rolling(n).cov(signed),xvar)
        add("KYLE_LAMBDA",f"trade_close_proxy_ols_n{n}",slope,"F-KYLE-LAMBDA",
            "OLS price change on signed base volume using transaction closes as midpoint proxy")
        add("KYLE_R2",f"trade_close_proxy_ols_n{n}",change.rolling(n).corr(signed)**2,"F-KYLE-LAMBDA")
    liqb,liqs=field("liq_buy_notional"),field("liq_sell_notional")
    add("DERIV_LIQ_IMBALANCE","closing_side_notional",_safe(liqb-liqs,liqb+liqs))
    add("DERIV_LIQ_SIDE","closing_side_sign",np.sign(liqb-liqs))
    add("DERIV_LIQ_SIZE","observed_total",liqb+liqs)
    if tf in ("1s","5s","15s","30s"):
        for label,value in (("SECOND_TAKER_SHARE",_safe(buy,vo)),("SECOND_TRADE_COUNT",field("trades")),
                            ("SECOND_MOVE_PER_DOLLAR",_safe(np.log(_safe(cl,cl.shift())).abs(),quote))):
            add(label,"closed",value)
        add("SECOND_TURNOVER_BURST","native",field("turnover_matched_slot_ratio"),
            note="Requires matched historical slot baseline")
    else:
        for label,param in (("SECOND_TAKER_SHARE","closed"),("SECOND_TRADE_COUNT","closed"),
                            ("SECOND_MOVE_PER_DOLLAR","closed"),("SECOND_TURNOVER_BURST","native")):
            add(label,param,nan,note="Requires second bars")
    # Round levels are computed only when the verified symbol tick or a
    # predeclared compatible round-number step is supplied.
    for mul in (10,100,1000):
        tick=field("tick_size")*mul
        under=np.floor(_safe(cl,tick))*tick
        add("STRUCT_ROUND",f"ticks{mul}",_safe(cl-under,atr))
    for period in (1,7,14):
        if FIXED.get(tf,86400)<86400:
            # Full prehistory required at each exact slot; avoid calendar wrap.
            denom=pd.Series(0.,index=idx)
            for day in range(1,period+1):
                old=vo.reindex(idx-pd.Timedelta(days=day))
                denom+=pd.Series(old.values,index=idx)
            ratio=_safe(vo,denom/period)
        else:
            ratio=nan
        add("VOLUME_TOD",f"utc_{period}d",ratio,note="Same UTC close slot on each prior calendar day")
    def src(symbol):
        value=ctx.get(symbol)
        if isinstance(value,pd.DataFrame):
            value=value.get("close")
        if isinstance(value,pd.Series):
            _utc(value.index)
            return value.astype(float)
        return pd.Series(dtype=float,index=pd.DatetimeIndex([],tz="UTC"))
    def at(series,index):
        return pd.Series(series.reindex(index).values,index=idx,dtype=float)
    def lag(s,seconds):
        return at(s,idx-pd.Timedelta(seconds=seconds))
    btc,eth=src("btc"),src("eth")
    add("CROSS_ETH_BTC","synthetic_ratio",_safe(at(eth,idx),at(btc,idx)),
        note="Synthetic aligned perpetual ETH/BTC ratio")
    for sym,s in (("btc",btc),("eth",eth)):
        base_secs=None
        if len(s)>1:
            diff=s.index[1:]-s.index[:-1]
            base_secs=int(diff.min().total_seconds())
        for d in (1,5,15,30,60,180,300,900,1800,3600):
            if base_secs and base_secs<=d:
                # Lagged return measured on the leader at its native clock.
                a,b=lag(s,d),lag(s,d+base_secs)
                val=np.log(_safe(a,b))
            else:
                val=nan
            add("CROSS_LEAD_LAG",f"{sym}_{d}s",val,"F-CROSS-BTC-LEAD-LAG")
        for d in (3600,14400):
            r=np.log(_safe(at(s,idx),lag(s,d)))
            add("CROSS_MARKET_RETURN",f"{sym}_{d}s",r,"owner:market-context")
            add("CROSS_MARKET_TREND",f"{sym}_{d}s",np.sign(r),"owner:market-context")
            if base_secs and d>=base_secs:
                changes=np.log(s).diff().where(s.index.to_series().diff().eq(pd.Timedelta(seconds=base_secs)))
                v=changes.pow(2).rolling(d//base_secs).sum().pow(.5)
                volatility=at(v,idx)
            else:
                volatility=nan
            add("CROSS_MARKET_VOL",f"{sym}_{d}s",volatility,"owner:market-context")
    def cross_field(name):
        s=ctx.get(name)
        if isinstance(s,pd.Series):
            return at(s,idx)
        return field(name)
    add("CROSS_MARKET_BREADTH","training_up_share",cross_field("market_up_share"))
    for horizon in ("1h","4h","1d"):
        for kind in ("return","volume"):
            add("CROSS_RELATIVE_STRENGTH",f"rank_{kind}_{horizon}",cross_field(f"rank_{kind}_{horizon}"),
                note="Same-timestamp listed training universe only")
    _structure_extra(out,bars,atr)
    if tf in FIXED and tf!="1w":
        higher=[k for k in FRAMES if FIXED.get(k,32*86400)>FIXED[tf]
                and (k=="1M" or FIXED[k]%FIXED[tf]==0)][:3]
    else:
        higher=[]
    signs=[]
    pull=np.sign(cl-cl.shift())
    for span in higher:
        hbars=closed_bars(bars,span,tf)
        htrend=np.sign(hbars["close"]-hbars["open"])
        htrend=htrend.reindex(idx,method="ffill") if len(htrend) else nan
        signs.append(htrend)
        add("HIGHER_TREND",span,htrend,"owner:multi-timeframe")
        add("HIGHER_TREND_AGREEMENT",span,htrend*pull,"owner:multi-timeframe")
    if signs:
        mat=pd.concat(signs,axis=1)
        count=mat.eq(pull,axis=0).sum(axis=1).where(mat.notna().all(axis=1)&pull.notna())
        add("HIGHER_TREND_COUNT","three_or_available",count,"owner:multi-timeframe")


def _structure_extra(out,bars,atr):
    cl,op,hi,lo=(bars[k].astype(float) for k in ("close","open","high","low"))
    idx=bars.index
    for n in (2,4,8):
        # A pivot at i is published at i+n after both wings are closed.
        center=hi.shift(n)
        is_h=(center.gt(hi.shift(n+1).rolling(n).max()) &
              center.gt(hi.rolling(n).max()))
        center_l=lo.shift(n)
        is_l=(center_l.lt(lo.shift(n+1).rolling(n).min()) &
              center_l.lt(lo.rolling(n).min()))
        last_hi=center.where(is_h).ffill()
        last_lo=center_l.where(is_l).ffill()
        equal_hi=is_h & center.eq(last_hi.shift())
        equal_lo=is_l & center_l.eq(last_lo.shift())
        out.add("STRUCT_EQUAL",f"exact_confirmed_pivot{n}",
                (equal_hi.astype(float)-equal_lo.astype(float)).where(last_hi.shift().notna()&last_lo.shift().notna()),
                note="Exact equal-price branch; strict equal-price pivot clusters")
        high_break=cl.gt(last_hi.shift())&cl.shift().le(last_hi.shift())
        low_break=cl.lt(last_lo.shift())&cl.shift().ge(last_lo.shift())
        bearish=cl<op
        bullish=cl>op
        up_level=lo.where(bearish).ffill().shift().where(high_break).ffill()
        down_level=hi.where(bullish).ffill().shift().where(low_break).ffill()
        out.add("STRUCT_OB",f"last_opposite_candle_lower_pivot{n}",_safe(cl-up_level,atr),
                note="No displacement filter, causal break and prior opposite candle")
        out.add("STRUCT_OB",f"last_opposite_candle_upper_pivot{n}",_safe(cl-down_level,atr))


def feature_frame(bars,timeframe,context=None,sample_index=None):
    """Return one timeframe's grid after resetting recursive state across gaps.

    Optional context btc/eth are UTC base-bar DataFrames or close Series. Rank
    columns are precomputed from the same-timestamp eligible training universe.
    sample_index may contain solely exact timestamps on this timeframe.
    """
    if timeframe not in FRAMES:
        raise ValueError(f"Unknown timeframe: {timeframe}")
    idx_utc=_utc(bars.index)
    if str(bars.index.tz)!="UTC":
        bars=bars.set_axis(idx_utc)
    if any(k not in bars for k in REQUIRED):
        raise ValueError("Missing OHLCV")
    base=bars.loc[bars[list(REQUIRED)].notna().all(axis=1)]
    index=base.index if sample_index is None else _utc(sample_index)
    if not index.isin(base.index).all():
        raise ValueError("sample_index must match existing closed bar timestamps")
    if base.empty:
        return pd.DataFrame(index=index,columns=list(feature_metadata(timeframe)),dtype=np.float32)
    groups=_groups(base,timeframe)
    values=[]
    for _,block in base.groupby(groups,sort=False):
        subset=index[index.isin(block.index)]
        if subset.empty:
            continue
        result,meta=_segment(block,timeframe,context or {},subset)
        values.append(result)
    if not values:
        return pd.DataFrame(index=index,columns=list(feature_metadata(timeframe)),dtype=np.float32)
    return pd.concat(values) if len(values)>1 else values[0]


@lru_cache(maxsize=32)
def feature_metadata(timeframe):
    """Return deterministic feature metadata independent of symbol or data."""
    if timeframe not in FRAMES:
        raise ValueError(timeframe)
    idx=pd.DatetimeIndex(["2020-01-01T00:00:00Z"])
    bars=pd.DataFrame({k:np.ones(1) for k in REQUIRED},index=idx)
    _,meta=_segment(bars,timeframe,{},idx)
    return meta


if __name__ == "__main__":
    rng=np.random.default_rng(42)
    idx=pd.date_range("2020-01-01 00:01",periods=731,freq="min",tz="UTC")
    cl=100*np.exp(np.cumsum(rng.normal(0,.01,len(idx))))
    op=np.r_[cl[0],cl[:-1]]
    vo=rng.uniform(1,10,len(idx))
    bars=pd.DataFrame({"open":op,"close":cl,"high":np.maximum(op,cl)*1.001,
                       "low":np.minimum(op,cl)*.999,"volume":vo,"quote_volume":vo*cl,
                       "taker_buy_volume":vo*.52,"trades":np.ones(len(idx))},index=idx)
    sample=idx[::17]
    full=feature_frame(bars,"1m",sample_index=sample)
    part=feature_frame(bars.loc[:sample[-4]],"1m",sample_index=sample[:-3])
    np.testing.assert_allclose(full.loc[part.index],part,equal_nan=True)
    external=closed_bars(bars,"1h")
    assert len(external)==12
    broken=closed_bars(bars.drop(idx[7]),"1h")
    assert len(broken)==11 and external.index[0] not in broken.index
    assert list(full)==list(feature_metadata("1m"))
    # Independent direct estimators catch index rotation and stable-tie errors.
    x=np.log(cl)
    sample_i=np.array([250,479,700])
    n,k=128,5
    expected=[]
    for i in sample_i:
        window=x[i-n+1:i+1]
        lengths=[]
        for step in range(1,k+1):
            per_offset=[]
            for offset in range(step):
                walk=window[offset::step]
                per_offset.append(np.abs(np.diff(walk)).sum()*(n-1)/((len(walk)-1)*step**2))
            lengths.append(np.mean(per_offset))
        expected.append(np.polyfit(-np.log(np.arange(1,k+1)),np.log(lengths),1)[0])
    np.testing.assert_allclose(_higuchi(x,sample_i,n,k),expected,rtol=1e-8,atol=1e-10)
    from collections import Counter
    rounded=np.round(x,2)
    h=_entropy(rounded,128,3,1)
    for i in sample_i:
        window=rounded[i-127:i+1]
        patterns=Counter(tuple(np.argsort(window[j:j+3],kind="stable")) for j in range(126))
        ps=np.array(list(patterns.values()))/126
        np.testing.assert_allclose(h[i,0],-(ps*np.log2(ps)).sum(),atol=1e-10)
    h=_hurst(np.r_[np.nan,np.diff(x)],sample_i,128)
    for i,computed in zip(sample_i,h):
        diff=np.diff(x[i-128:i+1])
        scales=[4,8,16,32,64,128]
        av=[]
        for b in scales:
            blocks=diff.reshape(-1,b)
            ranges=np.ptp(np.cumsum(blocks-blocks.mean(axis=1,keepdims=True),axis=1),axis=1)
            av.append((ranges/np.std(blocks,axis=1,ddof=1)).mean())
        np.testing.assert_allclose(computed,np.polyfit(np.log(scales),np.log(av),1)[0],atol=1e-9)
    # Three completed unit buckets with all-buy, balanced, all-sell flow.
    vpin=_volume_buckets(np.array([1.,1.,1.]),np.array([1.,.5,0.]),np.ones(3),np.ones(3),2)
    np.testing.assert_allclose(vpin,[np.nan,.5,.5],equal_nan=True)
    # The sparse histogram's area must respect empty bins and its finite outer edges.
    for _ in range(50):
        b=rng.choice(np.arange(25),size=10,replace=False)
        weight=rng.integers(1,10,size=10).astype(float)
        poc,vah,val,fraction=_profile_snapshot(b+.1,weight,1.,.70)
        bins=dict(zip(b,weight))
        top=min(key for key,value in bins.items() if value==max(bins.values()))
        left=right=top
        acc=bins[top]
        target=.70*weight.sum()
        while acc<target:
            above=bins.get(right+1,0) if right<max(bins) else -1
            below=bins.get(left-1,0) if left>min(bins) else -1
            up=(above>below or (above==below and right-top<=top-left))
            take=above if up else below
            if take<0 or acc+take>target:
                break
            acc+=take
            if up:
                right+=1
            else:
                left-=1
        np.testing.assert_allclose([poc,vah,val,fraction],[top+.5,right+1,left,acc/weight.sum()])
    assert full.filter(like="GARCH__n128_").notna().any().any()
    print(f"{len(full.columns)} minute features; {len(part)} cutoff rows agree; closed-hour and gap tests pass")
    print("Three scalar estimator comparisons, 50 sparse profiles, VPIN bucket arithmetic and a fitted GARCH forecast pass")
