"""Independent reference calculations and truncated-input feature comparisons."""
from __future__ import annotations

import hashlib
import re

import numpy as np
import pandas as pd
from sealed_data import guard


_PERIOD_SECONDS = {"1s": 1, "5s": 5, "15s": 15, "30s": 30, "1m": 60,
                   "3m": 180, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600,
                   "2h": 7200, "4h": 14400, "12h": 43200, "1d": 86400, "1w": 604800}
_FORMULA = re.compile(r"^F_([^_]+)__(SMA|ROC|WILLIAMS_R|DONCHIAN_UPPER|DONCHIAN_LOWER|TIME_HOUR|TIME_WEEKDAY)__(?:n(\d+)|(utc))$")
_AUDIT_COLS = ["symbol", "timestamp", "feature_id", "check", "passed", "reason",
               "expected", "actual"]
# Seed 20261202, full-catalog-independent stream, sorted one-minute schema
# (sampled without replacement, before market OOS evaluation). The same
# formulas are audited on any closed clock carrying the given parameter.
FULL_DRAW = ("OBV__segment","MACD__24_52_18","STRUCT_BOS__pct0.08",
             "ACCELERATION__atrclock_n28","CROSS_MARKET_TREND__eth_3600s",
             "FISHER__n10","SWING_HIGH__pct0.006","SWING_LOW_LINE__atr2",
             "SWING_HIGH__pct0.003","SWING_HIGH_LINE__pct0.003")


def _rng(*args):
    digest = hashlib.sha256("|".join(map(str, args)).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def _independent(bars, fid, at):
    # Pure sliced OHLC formula, deliberately independent of feature constructors,
    # pandas' rolling implementation and any precomputed feature vectors.
    tf, name, raw_n, _ = _FORMULA.fullmatch(fid).groups()
    t = bars.index[at]
    if name == "TIME_HOUR":
        return t.tz_convert("UTC").hour
    if name == "TIME_WEEKDAY":
        return t.tz_convert("UTC").weekday()
    n = int(raw_n)
    needed = n + int(name == "ROC")
    if at + 1 < needed:
        return np.nan
    b = bars.iloc[at + 1 - needed:at + 1]
    if tf == "1M":
        periods = b.index.tz_convert("UTC").tz_localize(None).to_period("M")
        continuous = np.all(np.diff(periods.asi8) == 1)
    else:
        continuous = np.all((b.index[1:] - b.index[:-1]) ==
                            pd.Timedelta(seconds=_PERIOD_SECONDS[tf]))
    if not continuous:
        return np.nan
    c = b.close.to_numpy(dtype=float)
    if name == "SMA":
        return sum(c) / n
    if name == "ROC":
        return 100 * (c[-1] / c[0] - 1) if c[0] else np.nan
    high = max(b.high.to_numpy(dtype=float))
    low = min(b.low.to_numpy(dtype=float))
    if name == "DONCHIAN_UPPER":
        return high
    if name == "DONCHIAN_LOWER":
        return low
    return -100 * (high - c[-1]) / (high - low) if high > low else np.nan


def _ema(x, width, alpha):
    out=np.full(len(x),np.nan)
    if len(x)<width: return out
    out[width-1]=np.mean(x[:width])
    for i in range(width,len(x)):
        out[i]=alpha*x[i]+(1-alpha)*out[i-1]
    return out


def _pivots(close, distance):
    """Return lists of confirmed (index, price) extrema as of the final bar."""
    highs=[]; lows=[]
    direction=0; high=low=extreme=0
    for i,value in enumerate(close):
        if not np.isfinite(distance[i]) or distance[i]<=0:
            high=low=extreme=i
            continue
        if not direction:
            if value>close[high]: high=i
            if value<close[low]: low=i
            if value-close[low]>=distance[low]:
                lows.append((low,close[low])); direction=1; extreme=i
            elif close[high]-value>=distance[high]:
                highs.append((high,close[high])); direction=-1; extreme=i
        elif direction>0:
            if value>close[extreme]:
                extreme=i
            elif close[extreme]-value>=distance[extreme]:
                highs.append((extreme,close[extreme])); direction=-1; extreme=i
        else:
            if value<close[extreme]:
                extreme=i
            elif value-close[extreme]>=distance[extreme]:
                lows.append((extreme,close[extreme])); direction=1; extreme=i
    return highs,lows


def _full_reference(bars, suffix, at, context, timeframe):
    if at<0: return np.nan
    b=bars.iloc[:at+1]
    if timeframe=="1M":
        periods=b.index.tz_convert("UTC").tz_localize(None).to_period("M")
        gaps=np.flatnonzero(np.diff(periods.asi8)!=1)
    else:
        gaps=np.flatnonzero((b.index[1:]-b.index[:-1])!=pd.Timedelta(seconds=_PERIOD_SECONDS[timeframe]))
    if len(gaps): b=b.iloc[gaps[-1]+1:]
    c=b.close.to_numpy(dtype=float)
    if suffix=="OBV__segment":
        return np.sum(np.sign(np.diff(c))*b.volume.to_numpy(dtype=float)[1:])
    if suffix=="ACCELERATION__atrclock_n28":
        return ((np.log(c[-1])-np.log(c[-29]))-(np.log(c[-29])-np.log(c[-57])))/784 if len(c)>=57 else np.nan
    if suffix=="CROSS_MARKET_TREND__eth_3600s":
        eth=(context or {}).get("eth")
        if isinstance(eth,pd.DataFrame): eth=eth.get("close")
        t=b.index[-1]
        if not isinstance(eth,pd.Series): return np.nan
        prior=eth.get(t-pd.Timedelta(hours=1),np.nan)
        now=eth.get(t,np.nan)
        return np.sign(now-prior) if now>0 and prior>0 else np.nan
    if suffix=="MACD__24_52_18":
        spread=_ema(c,24,2/25)-_ema(c,52,2/53)
        valid=spread[np.isfinite(spread)]
        if len(valid)<18: return np.nan
        return valid[-1]-_ema(valid,18,2/19)[-1]
    if suffix=="FISHER__n10":
        p=(b.high+b.low)*.5
        pos=(p-p.rolling(10).min())/(p.rolling(10).max()-p.rolling(10).min())
        raw=(2*pos-1).iloc[9:].fillna(0.)
        z=0.; fish=0.
        if raw.empty: return np.nan
        for value in raw:
            z=.33*value+.67*z
            if abs(z)>.99: z=np.sign(z)*.999
            fish=np.arctanh(z)+.5*fish
        return fish
    family,param=suffix.split("__")
    if param.startswith("atr"):
        prev=np.r_[c[0],c[:-1]]
        tr=np.maximum(b.high.to_numpy(),prev)-np.minimum(b.low.to_numpy(),prev)
        band=2*_ema(tr,14,1/14)
    else:
        band=c*float(param.removeprefix("pct"))
    if family=="STRUCT_BOS":
        if len(c)<2:return np.nan
        h,l=_pivots(c[:-1],band[:-1])
        if min(len(h),len(l))<2: return np.nan
        if h[-1][1]>h[-2][1] and l[-1][1]>l[-2][1]:
            return float(c[-2]<=h[-1][1]<c[-1])
        if h[-1][1]<h[-2][1] and l[-1][1]<l[-2][1]:
            return -float(c[-2]>=l[-1][1]>c[-1])
        return 0.
    h,l=_pivots(c,band)
    chosen=h if "HIGH" in family else l
    if family=="SWING_HIGH":
        return chosen[-1][1] if chosen else np.nan
    if len(chosen)<2: return np.nan
    t0,p0=chosen[-2]; t1,p1=chosen[-1]
    return p0+(p1-p0)*(len(c)-1-t0)/(t1-t0)


def _cut(inputs, t):
    if inputs is None:
        return None
    if isinstance(inputs, (pd.Series, pd.DataFrame)) and isinstance(inputs.index, pd.DatetimeIndex):
        return inputs.loc[:t]
    if isinstance(inputs, dict):
        return {k: _cut(v, t) for k, v in inputs.items()}
    if np.isscalar(inputs):
        return inputs
    raise TypeError("Truncate external context at its raw source through recompute(cutoff)")


def _comparison(symbol, t, fid, kind, expected, actual):
    if pd.isna(expected) and pd.isna(actual):
        passed, reason = None, "both unavailable; no numeric test"
    elif not np.isfinite(expected) or not np.isfinite(actual):
        passed, reason = False, "finite/missing mismatch"
    else:
        # Float32 storage may round independently computed float64 formulas.
        a = np.float32(actual)
        e = np.float32(expected)
        spacing = max(abs(float(np.spacing(a))), abs(float(np.spacing(e))))
        same_kernel=kind in {"pit","pit_raw","pit_missing"}
        passed = bool(a==e) if same_kernel else abs(float(a)-float(e))<=2*spacing
        reason = ("identical stored float32" if same_kernel else "within two float32 ULP") if passed else "numeric mismatch"
    return dict(symbol=symbol, timestamp=t, feature_id=fid, check=kind, passed=passed,
                reason=reason, expected=expected, actual=actual)


def audit_features(base, bars, features, *, symbol, timeframe, base_freq="1m",
                   context=None, target_year=None, n_triples=64, seed=20261202,
                   feature_ids=None, recompute=None):
    """Return audit comparisons; never count missing/missing as an observation.

    All frame indices are ordered UTC close boundaries. Pass recompute(cutoff)
    if context is derived from prices or shared upstream aggregates: it must
    truncate those raw sources as well. The callback may return one feature row
    (Series) or a time-indexed frame. n_triples is a lower target for numeric
    comparisons where available. Clustered sampling at random timestamps lets
    multiple features share a full-history recomputation. feature_ids allows
    the caller to rerun every provisionally selected feature before acceptance.
    """
    from study_features import closed_bars, feature_frame

    eligible = features.index
    if not isinstance(eligible, pd.DatetimeIndex) or eligible.tz is None:
        raise ValueError("audit requires timezone-aware feature decision times")
    if not eligible.is_unique or not eligible.is_monotonic_increasing:
        raise ValueError("audit feature timestamps must be sorted and unique")
    if len(eligible):
        guard(eligible.max())
    for prices in (base,bars):
        if len(prices):
            guard(prices.index.max()-pd.Timedelta(milliseconds=1))
    if target_year is not None:
        eligible = eligible[eligible.year == int(target_year)]
    candidates = list(features.columns if feature_ids is None else feature_ids)
    if set(candidates).difference(features.columns):
        raise KeyError("requested audit features missing from stored feature frame")
    if len(eligible) == 0 or len(candidates) == 0:
        return pd.DataFrame(columns=_AUDIT_COLS)
    rows = []
    rand = _rng(seed, symbol, timeframe, target_year)
    for suffix in FULL_DRAW:
        fid=f"F_{timeframe}__{suffix}"
        if fid not in features: continue
        dates=eligible[features.loc[eligible,fid].notna()]
        if not len(dates): dates=eligible[-1:]
        t=dates[int(rand.integers(len(dates)))]
        at=bars.index.get_indexer([t],method="pad")[0]
        expected=_full_reference(bars,suffix,at,context,timeframe)
        rows.append(_comparison(symbol,t,fid,"independent_catalog",expected,features.at[t,fid]))
    pool = sorted(fid for fid in features if _FORMULA.fullmatch(fid))
    if pool:
        sample = _rng(seed, "independent", timeframe).choice(
            pool, size=min(10, len(pool)), replace=False)
        for fid in sample:
            dates = eligible[features.loc[eligible, fid].notna()]
            if not len(dates):
                dates = eligible[-1:]
            # A finite post-warmup date is chosen without consulting the labels.
            t = dates[int(rand.integers(len(dates)))]
            at = bars.index.get_indexer([t], method="pad")[0]
            expected = _independent(bars, fid, at) if at >= 0 else np.nan
            rows.append(_comparison(symbol, t, fid, "independent", expected, features.at[t, fid]))
    if not n_triples:
        return pd.DataFrame(rows, columns=_AUDIT_COLS)
    sample_dates = rand.permutation(len(eligible))
    count = 0
    tested = set()
    # Always draw multiple dates when coverage and budget permit. Selection is
    # independent of labels, feature importance, rankings and trading outcomes.
    per_date = max(1, min(len(candidates), int(np.ceil(np.sqrt(n_triples)))))
    max_empty_dates = max(16, 2 * n_triples)
    empty_dates = 0
    for pos in sample_dates:
        t = eligible[int(pos)]
        finite = features.loc[t, candidates].notna().to_numpy()
        available = np.asarray(candidates, dtype=object)[finite]
        if not len(available):
            empty_dates += 1
            if empty_dates >= max_empty_dates:
                break
            continue
        unseen = [fid for fid in available if fid not in tested]
        size = min(per_date, len(available), n_triples - count)
        chosen = []
        if unseen:
            chosen = list(rand.choice(unseen, min(size, len(unseen)), replace=False))
        if len(chosen) < size:
            rest = [fid for fid in available if fid not in chosen]
            chosen.extend(rand.choice(rest, size - len(chosen), replace=False))
        if recompute is None:
            cut_bars = closed_bars(base.loc[:t], timeframe, base_freq=base_freq)
            result = feature_frame(cut_bars, timeframe, context=_cut(context, t),
                                   sample_index=cut_bars.index[-1:])
        else:
            result = recompute(t)
        actual = result if isinstance(result, pd.Series) else result.iloc[-1]
        if not isinstance(result, pd.Series) and result.index[-1] > t:
            raise ValueError("point-in-time callback returned a future row")
        for fid in chosen:
            rows.append(_comparison(symbol, t, fid, "pit", actual[fid], features.at[t, fid]))
        absent=np.asarray(candidates,dtype=object)[~finite]
        if len(absent):
            mask_rng=_rng(seed,symbol,timeframe,t,"missingness")
            for fid in mask_rng.choice(absent,min(per_date,len(absent)),replace=False):
                rows.append(_comparison(symbol,t,fid,"pit_missing",actual[fid],features.at[t,fid]))
        tested.update(chosen)
        count += len(chosen)
        if count >= n_triples:
            break
    return pd.DataFrame(rows, columns=_AUDIT_COLS)


def _selftest():
    import json
    from study_features import closed_bars, feature_frame
    rand = _rng(20261202, "audit-selftest")
    idx = pd.date_range("2020-03-01 00:01", periods=3000, freq="min", tz="UTC")
    c = 100 * np.exp(np.cumsum(rand.normal(0, 0.007, len(idx))))
    o = np.r_[c[0], c[:-1]]
    base = pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.0001,
                         "low": np.minimum(o, c) * .9999, "close": c,
                         "volume": rand.uniform(0.1, 10., len(c))}, index=idx)
    bars = closed_bars(base, "5m")
    context={"eth":base.close}
    stored = feature_frame(bars, "5m",context=context)
    a = audit_features(base, bars, stored, symbol="SYNTH", timeframe="5m", n_triples=32,context=context)
    passed = a[a["passed"].eq(True)].groupby("check").size().to_dict()
    failed = a[a["passed"].eq(False)]
    print(json.dumps({"synthetic": True, "checks_passed": passed,
                      "checks_failed": len(failed), "features": len(stored.columns)}))
    if len(failed):
        print(failed[["feature_id", "reason", "expected", "actual"]].head(5).to_string(index=False))
    assert (not len(failed) and passed.get("independent")==10 and
            passed.get("independent_catalog")==10 and passed.get("pit")==32)


def catalog_draw(seed=20261202):
    """Uniform deterministic draw over every unique catalogue formula/parameter ID."""
    from study_features import feature_metadata
    candidates=sorted(key.split("__",1)[1] for key in feature_metadata("1m"))
    return list(_rng(seed,"full-catalog-independent").choice(candidates,10,replace=False))


if __name__ == "__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--draw",action="store_true")
    args=p.parse_args()
    if args.draw:
        print(" | ".join(catalog_draw()))
    else:
        _selftest()
