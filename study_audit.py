"""Independent reference calculations and truncated-input feature comparisons."""
from __future__ import annotations

import hashlib
import re

import numpy as np
import pandas as pd


_PERIOD_SECONDS = {"1s": 1, "5s": 5, "15s": 15, "30s": 30, "1m": 60,
                   "3m": 180, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600,
                   "2h": 7200, "4h": 14400, "12h": 43200, "1d": 86400, "1w": 604800}
_FORMULA = re.compile(r"^F_([^_]+)__(SMA|ROC|WILLIAMS_R|DONCHIAN_UPPER|DONCHIAN_LOWER|TIME_HOUR|TIME_WEEKDAY)__(?:n(\d+)|(utc))$")
_AUDIT_COLS = ["symbol", "timestamp", "feature_id", "check", "passed", "reason",
               "expected", "actual"]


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
        passed = abs(float(a) - float(e)) <= 2 * spacing
        reason = "within two float32 ULP" if passed else "numeric mismatch"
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
    if target_year is not None:
        eligible = eligible[eligible.year == int(target_year)]
    candidates = list(features.columns if feature_ids is None else feature_ids)
    if set(candidates).difference(features.columns):
        raise KeyError("requested audit features missing from stored feature frame")
    if len(eligible) == 0 or len(candidates) == 0:
        return pd.DataFrame(columns=_AUDIT_COLS)
    rows = []
    rand = _rng(seed, symbol, timeframe, target_year)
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
    c = 100 * np.exp(np.cumsum(rand.normal(0, 0.001, len(idx))))
    o = np.r_[c[0], c[:-1]]
    base = pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.0001,
                         "low": np.minimum(o, c) * .9999, "close": c,
                         "volume": rand.uniform(0.1, 10., len(c))}, index=idx)
    bars = closed_bars(base, "5m")
    stored = feature_frame(bars, "5m")
    a = audit_features(base, bars, stored, symbol="SYNTH", timeframe="5m", n_triples=32)
    passed = a[a["passed"].eq(True)].groupby("check").size().to_dict()
    failed = a[a["passed"].eq(False)]
    print(json.dumps({"synthetic": True, "checks_passed": passed,
                      "checks_failed": len(failed), "features": len(stored.columns)}))
    if len(failed):
        print(failed[["feature_id", "reason", "expected", "actual"]].head(5).to_string(index=False))
    assert not len(failed) and passed.get("independent") == 10 and passed.get("pit") == 32


if __name__ == "__main__":
    _selftest()
