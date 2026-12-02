"""Purged quarterly walk-forward score shards and whole-night multiplicity control.

Scores are macro averages of partition-level OOS statistics. A partition is one
coin, calendar quarter, event stratum and binary target. The fitted orientation
and decile boundaries use only previously settled, embargoed observations.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from sealed_data import guard


EMBARGO = pd.Timedelta(hours=4)
TARGETS = ("reverse", "triple_win")


def _seed(*parts):
    digest = hashlib.sha256(json.dumps(parts, default=str).encode()).digest()
    return int.from_bytes(digest[:8], "little")


def _stamp(values):
    if pd.api.types.is_numeric_dtype(values):
        raise ValueError("Convert numeric timestamp units explicitly before scoring")
    return pd.to_datetime(values, utc=True, errors="raise")


def _auc(ranks, labels):
    positive = labels == 1
    n = len(labels)
    wins = int(positive.sum())
    losses = n - wins
    if not wins or not losses:
        return np.nan
    return (ranks[positive].sum() - wins * (wins + 1) / 2) / (wins * losses)


def _rank_ic(a, b):
    a = a - a.mean()
    b = b - b.mean()
    norm = np.sqrt(np.sum(a * a) * np.sum(b * b))
    return np.sum(a * b) / norm if norm else np.nan


def _codes(values):
    """Order-preserving dense integer codes for linear-time exact subset ranks."""
    codes, _ = pd.factorize(values, sort=True)
    return codes.astype(np.int32, copy=False)


def _ranks(codes):
    if not len(codes):
        return np.empty(0)
    counts = np.bincount(codes)
    midrank = np.cumsum(counts, dtype=np.int64) - (counts - 1) * 0.5
    return midrank[codes]


def _metrics(x_train, x_test, labels, net_test, tr_codes, te_codes, net_codes, *, descriptive):
    """Share ranks across real/shuffled binary labels with identical missingness."""
    cache, result = {}, {}
    finite_train, finite_test = np.isfinite(x_train), np.isfinite(x_test)
    for key, (train_y, test_y) in labels.items():
        # Labels have already been validated. Avoid allocating full masks when
        # the worker supplied a completely labelled pullback/barrier stratum.
        tr_missing, te_missing = np.isnan(train_y), np.isnan(test_y)
        maskkey = (tr_missing.tobytes() if tr_missing.any() else None,
                   te_missing.tobytes() if te_missing.any() else None)
        item = cache.get(maskkey)
        if item is None:
            tr, te = finite_train & ~tr_missing, finite_test & ~te_missing
            a, b = x_train[tr], x_test[te]
            ar = _ranks(tr_codes[tr])
            br = _ranks(te_codes[te])
            item = (tr, te, ar, br, a, b, {})
            cache[maskkey] = item
        tr, te, ar, br, a, b, stats = item
        auc_train = _auc(ar, train_y[tr])
        auc = _auc(br, test_y[te])
        direction = np.sign(auc_train - 0.5)
        out = dict(n_train=len(a), n_test=len(b), raw_auc=np.nan, AUC=np.nan,
                   IC=np.nan, decile_net_bp=np.nan, orientation=np.nan, n_top=0, n_bottom=0)
        result[key] = out
        if not np.isfinite(auc_train) or not np.isfinite(auc):
            continue
        out.update(raw_auc=auc, AUC=0.5 + direction * (auc - 0.5), orientation=direction)
        if not descriptive or key[0] != "real" or direction == 0:
            continue
        if not stats:
            net = net_test[te]
            available = np.isfinite(net)
            stats["ic"] = np.nan
            if available.sum() > 1:
                fr = br if available.all() else _ranks(te_codes[te][available])
                stats["ic"] = _rank_ic(fr, _ranks(net_codes[te][available]))
            lo, hi = np.quantile(a, [0.1, 0.9])
            bottom, top = (b <= lo) & available, (b >= hi) & available
            stats["high"] = int(top.sum()) if hi > lo else 0
            stats["low"] = int(bottom.sum()) if hi > lo else 0
            stats["spread"] = (net[top].mean() - net[bottom].mean()
                               if stats["high"] and stats["low"] else np.nan)
        out.update(IC=direction * stats["ic"], decile_net_bp=direction * stats["spread"],
                   n_top=stats["high"] if direction > 0 else stats["low"],
                   n_bottom=stats["low"] if direction > 0 else stats["high"])
    return result


def _permute(months, rng):
    """Permute complete outcome tuples, separately inside each surviving month."""
    perm = np.arange(len(months))
    for month in np.unique(months):
        pos = np.flatnonzero(months == month)
        perm[pos] = rng.permutation(pos)
    return perm


def _noise_column(X, i, months, symbol, batch_id, timestamp):
    source = X[:, i % X.shape[1]]
    eligible = np.isfinite(source)
    kind = i % 3
    out = np.full(len(source), np.nan)
    # Independent calendar-month streams keep noise and null controls deterministic
    # when the same full-history inputs are scored in more than one year job.
    for month in np.unique(months):
        pos = np.flatnonzero((months == month) & eligible)
        if not len(pos):
            continue
        rng = np.random.default_rng(_seed("noise", symbol, batch_id, i, str(month),
                                         str(timestamp[pos[0]])))
        if kind == 2:
            out[pos] = rng.permutation(source[pos])
        else:
            draws = rng.standard_normal(len(pos))
            out[pos] = draws.cumsum() if kind == 1 else draws
    return out


def _feature_meta(metadata, fid):
    if metadata is None or fid not in metadata:
        return {"family": "", "params": "", "definition_ref": ""}
    row = metadata[fid]
    params = row.get("params", "")
    return {"family": str(row.get("family", "")),
            "params": json.dumps(params, sort_keys=True, default=str)
            if not isinstance(params, str) else params,
            "definition_ref": str(row.get("definition_ref", ""))}


def score_batch(events, X, shifted_X, *, symbol, role, batch_id, timeframe,
                threshold, metadata=None, target_year=None):
    """Return one row per coin-quarter, candidate/control and target.

    events: timestamp and label_end tz-aware datetime-like, reverse (REVERSE=1),
    triple_win (win=1), net_bp. Supply settled prior history, not just target_year.
    Missing targets are permitted. Align input indices and order exactly. shifted_X
    is the same feature sampled one *input bar* earlier by the caller. Use a
    stable batch_id across different coins and years. No feature uses a label
    or a future-derived direction at inference. Reject intersecting OOS folds.
    """
    if not events.index.equals(X.index) or not X.index.equals(shifted_X.index):
        raise ValueError("event / feature row alignment differs")
    if not X.columns.equals(shifted_X.columns) or not X.columns.is_unique:
        raise ValueError("shifted feature schema differs or contains duplicates")
    if role not in {"training", "transfer", "excluded"}:
        raise ValueError("unknown coin role")
    if role == "excluded" or X.empty:
        return pd.DataFrame()
    t = pd.DatetimeIndex(_stamp(events["timestamp"]))
    e = pd.DatetimeIndex(_stamp(events["label_end"]))
    if not t.is_monotonic_increasing or t.hasnans:
        raise ValueError("event timestamps must be valid and ordered")
    guard(t.max())
    if not e.isna().all():
        guard(e.max())
    if np.any((e < t) & ~e.isna()):
        raise ValueError("label end precedes prediction")
    vals = X.to_numpy(copy=False)
    shifts = shifted_X.to_numpy(copy=False)
    returns = events.net_bp.to_numpy(dtype=float)
    return_codes = _codes(returns)
    targets = {s: pd.to_numeric(events[s], errors="raise").to_numpy(dtype=float)
               for s in TARGETS if s in events and events[s].notna().any()}
    if not targets:
        return pd.DataFrame()
    for outcome in targets.values():
        if (~np.isin(outcome[np.isfinite(outcome)], [0, 1])).any():
            raise ValueError("binary labels must be 0, 1 or missing")
    periods = t.tz_convert(None).to_period("Q")
    months = np.asarray(t.year * 12 + t.month)
    splits = []
    for q in periods.unique():
        if target_year is not None and q.year != int(target_year):
            continue
        start = q.start_time.tz_localize("UTC")
        stop = (q + 1).start_time.tz_localize("UTC")
        train = np.flatnonzero((t < start - EMBARGO) & (e < start - EMBARGO))
        test = np.flatnonzero((t >= start) & (t < stop) & (e < stop))
        if not len(test):
            continue
        train_perm = _permute(months[train], np.random.default_rng(_seed(
            "label", symbol, timeframe, str(threshold), str(q), "train")))
        test_perm = _permute(months[test], np.random.default_rng(_seed(
            "label", symbol, timeframe, str(threshold), str(q), "test")))
        y_split = {}
        for target, y in targets.items():
            y_split["real", target] = (y[train], y[test])
            y_split["shuffled", target] = (y[train[train_perm]], y[test[test_perm]])
        splits.append((str(q), q.year, train, test, y_split, returns[test], return_codes[test]))
    if not splits:
        return pd.DataFrame()
    k = X.shape[1]
    n_noise = max(50, math.ceil(k / 4)) if role == "training" else 0
    def evaluate_column(i):
        rows = []
        null = i >= k
        if null:
            j = i - k
            fid = f"NOISE__{batch_id}__{j:04d}"
            x = _noise_column(vals, j, months, symbol, str(batch_id), t)
            shifted = None
            meta = {"family": "NOISE", "params": str(j), "definition_ref":
                    ("normal", "random_walk_month_reset", "real_permuted_coin_month")[j % 3]}
        else:
            fid = str(X.columns[i])
            x = np.ascontiguousarray(vals[:, i], dtype=np.float64)
            shifted = np.ascontiguousarray(shifts[:, i], dtype=np.float64)
            meta = _feature_meta(metadata, fid)
        x_codes = _codes(x)
        s_codes = None if shifted is None else _codes(shifted)
        for quarter, year, train, test, y_split, returns_test, net_codes in splits:
            x_tr, x_te = x[train], x[test]
            tc, vc = x_codes[train], x_codes[test]
            stats = _metrics(x_tr, x_te, y_split, returns_test, tc, vc, net_codes,
                             descriptive=not null)
            if shifted is not None:
                shift_tr, shift_te = shifted[train], shifted[test]
                # The shift comparison uses exactly the same observations on
                # each side, including per-target label availability.
                joint_tr = np.isfinite(x_tr) & np.isfinite(shift_tr)
                joint_te = np.isfinite(x_te) & np.isfinite(shift_te)
                paired = (stats if np.array_equal(joint_tr, np.isfinite(x_tr)) and
                          np.array_equal(joint_te, np.isfinite(x_te)) else
                          _metrics(np.where(joint_tr, x_tr, np.nan),
                                   np.where(joint_te, x_te, np.nan), y_split,
                                   returns_test, tc, vc, net_codes, descriptive=False))
                moved = _metrics(np.where(joint_tr, shift_tr, np.nan),
                                 np.where(joint_te, shift_te, np.nan), y_split,
                                 returns_test, s_codes[train], s_codes[test], net_codes,
                                 descriptive=False)
            for target in targets:
                candidate_id = json.dumps([fid, str(timeframe), str(threshold), target],
                                          separators=(",", ":"), ensure_ascii=True)
                row = dict(candidate_id=candidate_id, feature_id=fid, batch_id=str(batch_id),
                           timeframe=str(timeframe), threshold=str(threshold), target=target,
                           symbol=symbol, role=role, quarter=quarter, year=year, is_null=null,
                           **meta)
                row.update(stats["real", target])
                perm = stats["shuffled", target]
                row.update(shuffle_auc=perm["AUC"], shuffle_raw_auc=perm["raw_auc"])
                if shifted is not None:
                    row.update(shift_auc=moved["real", target]["AUC"],
                               shuffle_shift_auc=moved["shuffled", target]["AUC"],
                               paired_auc=paired["real", target]["AUC"],
                               shuffle_paired_auc=paired["shuffled", target]["AUC"])
                rows.append(row)
        return rows
    requested_threads = int(os.environ.get("STUDY_SCORE_THREADS",
                            "4" if os.environ.get("GITHUB_ACTIONS") == "true" else "1"))
    # Cap live column temporaries at an estimated 1.5 GiB. Ordered map keeps
    # registry ordering stable for repeated jobs regardless of GHA core count.
    thread_cap = max(1, (1536 * 2**20) // max(1, len(t) * 256))
    workers = min(4, os.cpu_count() or 1, max(requested_threads,1), thread_cap)
    if workers == 1:
        return pd.DataFrame(r for i in range(k+n_noise) for r in evaluate_column(i))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return pd.DataFrame(r for rows in pool.map(evaluate_column, range(k+n_noise)) for r in rows)


def h2_counts(events, *, symbol, timeframe, threshold, role, target_year=None):
    """Descriptive H2 counts, separate per symbol, year, timeframe and threshold.

    Compare slow, low-volume pullbacks (both ratios <1) with fast ones (speed
    ratio >1). Denominators and numerators are returned for transparent pooling.
    """
    cols = {"timestamp", "pullback_speed_ratio", "pullback_volume_ratio", "reverse"}
    if not cols.issubset(events):
        return pd.DataFrame()
    e = events.copy()
    if "event_type" in e:
        e=e[e.event_type.isin(["pullback_onset","pullback_bounce"])].copy()
    else:
        e["event_type"]="pullback"
    e["year"] = _stamp(e.timestamp).dt.year
    if target_year is not None:
        e = e[e.year == int(target_year)]
    s = e.pullback_speed_ratio
    v = e.pullback_volume_ratio
    pref = np.isfinite(s) & np.isfinite(v) & e.reverse.isin([0, 1])
    e = e.loc[pref].copy()
    e["regime"] = np.select([(s[pref] < 1) & (v[pref] < 1), s[pref] > 1],
                            ["slow_low", "fast"], default="other")
    r = e.groupby(["year","event_type","regime"]).reverse.agg(n="count", reverses="sum").reset_index()
    r["continues"] = r.n - r.reverses
    r["continuation_rate"] = r.continues / r.n
    return r.assign(symbol=symbol, timeframe=timeframe, threshold=str(threshold), role=role)


def _bh(p):
    """Benjamini-Hochberg across the full declared, tested family; NaN counts as p=1."""
    values = np.nan_to_num(np.asarray(p, dtype=float), nan=1.0)
    if len(values) == 0:
        return values
    order = np.argsort(values, kind="stable")
    sorted_q = values[order] * len(values) / np.arange(1, len(values) + 1)
    q = np.empty_like(values)
    q[order] = np.minimum.accumulate(sorted_q[::-1])[::-1].clip(0, 1)
    return q


def _empirical_p(values, null_scores):
    n = np.sort(np.asarray(null_scores.dropna(), dtype=float))
    v = np.asarray(values, dtype=float)
    out = (1 + len(n) - np.searchsorted(n, v, side="left")) / (1 + len(n))
    return np.where(np.isfinite(v), out, np.nan)


def _stability(folds, group, raw):
    grouped = folds.groupby(["candidate_id", group], sort=False)[raw].mean().dropna()
    direction = np.sign(folds.groupby("candidate_id", sort=False)[raw].mean() - 0.5)
    sign = np.sign(grouped - 0.5)
    same = sign.ne(0) & sign.eq(direction.reindex(sign.index, level="candidate_id").to_numpy())
    return same.groupby(level=0).sum(), grouped.groupby(level=0).size()


def _paired_shift(folds, a, b):
    paired = folds.dropna(subset=[a, b])
    means = paired.groupby("candidate_id", sort=False)[[a, b]].mean()
    return (means[b] - 0.5) / (means[a] - 0.5).where(means[a] > 0.5)


def finalize(folds, audit_results=None):
    """Return (whole-night registry, fold-level atlas without noise, summary dict).

    Merge exactly one score per coin-quarter/stratum/candidate, deduplicating
    identical deliveries only. Transfer rows cannot affect any ranked metric.
    Audit rows carry feature_id, check ('pit'|'independent'), passed and reason.
    Missing finite PIT evidence withholds KEEP. Ranking consumers must exclude
    LEAK, failed checks and UNRELIABLE runs and omit transfer-only columns from TOP.
    """
    if isinstance(folds, (list, tuple)):
        folds = pd.concat(folds, ignore_index=True) if len(folds) else pd.DataFrame()
    if folds is None or folds.empty:
        return pd.DataFrame(), pd.DataFrame(), {"status": "NO_OOS_FOLDS", "keep": 0}
    f = folds.drop_duplicates()
    pk = ["candidate_id", "symbol", "quarter", "role"]
    if f.duplicated(pk).any():
        raise ValueError("conflicting duplicate fold records or repeated hypothesis")
    tr = f[f.role.eq("training")]
    atlas = f[~f.is_null].copy()
    tr_real = tr[~tr.is_null]
    meta = ["candidate_id", "feature_id", "family", "timeframe", "params", "definition_ref",
            "threshold", "target"]
    reg = tr_real[meta].drop_duplicates().set_index("candidate_id")
    if reg.index.has_duplicates:
        raise ValueError("inconsistent metadata on the same candidate")
    if reg.empty:
        return reg.reset_index(), atlas, {"status": "NO_TRAINING_FOLDS", "keep": 0}
    g = tr_real.groupby("candidate_id", sort=False)
    for col in ["AUC", "IC", "decile_net_bp", "raw_auc", "shuffle_auc", "shift_auc",
                "shuffle_shift_auc", "shuffle_raw_auc"]:
        reg[col] = g[col].mean()
    reg["oos_folds"] = g.AUC.count()
    reg["n_oos_events_with_feature"] = g.n_test.sum()
    null = tr[tr.is_null].groupby("candidate_id", sort=False)[["AUC", "shuffle_auc"]].mean()
    n_null = int(null.AUC.notna().sum())
    n_shuffle_null = int(null.shuffle_auc.notna().sum())
    for prefix, acol, rcol, scol, nc in [
        ("", "AUC", "raw_auc", "shift_auc", n_null),
        ("shuffle_", "shuffle_auc", "shuffle_raw_auc", "shuffle_shift_auc", n_shuffle_null),
    ]:
        reg[prefix + "p"] = _empirical_p(reg[acol], null[acol])
        reg[prefix + "q"] = _bh(reg[prefix + "p"])
        for group, label in [("year", "years"), ("symbol", "coins")]:
            same, n = _stability(tr_real, group, rcol)
            reg[prefix + label + "_same_sign"] = same.reindex(reg.index).fillna(0).astype(int)
            reg[prefix + label + "_available"] = n.reindex(reg.index).fillna(0).astype(int)
        reg[prefix + "shift_retention"] = _paired_shift(tr_real, prefix + "paired_auc", scol).reindex(reg.index)
        reg[prefix + "beats_noise"] = (nc >= 500) & reg[acol].gt(0.5) & reg[prefix + "q"].le(0.05)
    # Coverage count uses all OOS calendar years in this stratum rather than
    # letting an intermittently missing feature define its own denominator.
    eligible = tr_real[tr_real.n_test.gt(0)].groupby(["timeframe", "threshold", "target"]).year.nunique()
    keys = pd.MultiIndex.from_frame(reg[["timeframe", "threshold", "target"]])
    reg["years_required"] = eligible.reindex(keys).fillna(0).clip(upper=4).astype(int).to_numpy()
    transfer = atlas[atlas.role.eq("transfer")].groupby(["candidate_id", "symbol"]).raw_auc.mean().dropna()
    trsign = np.sign(reg.raw_auc - 0.5)
    tsign = np.sign(transfer - 0.5)
    tmatch = tsign.ne(0) & tsign.eq(trsign.reindex(tsign.index, level="candidate_id").to_numpy())
    reg["transfer_coins_same_sign"] = tmatch.groupby(level=0).sum().reindex(reg.index)
    reg["transfer_coins_available"] = tsign.groupby(level=0).count().reindex(reg.index).fillna(0).astype(int)
    reg, summary = apply_gates(reg, n_null, n_shuffle_null, audit_results)
    return reg.reset_index(), atlas, summary


def apply_gates(reg, n_null, n_shuffle_null, audit_results):
    """Identical final decision for the in-memory and out-of-core reducers."""
    reg["bull_luck_flag"] = (reg.years_same_sign < 3) | (reg.coins_same_sign < 2)
    reg["pit_passes"] = 0
    reg["audit_mismatches"] = 0
    unique_audits = pd.DataFrame()
    if audit_results is not None and len(audit_results):
        a = pd.concat(audit_results, ignore_index=True) if isinstance(audit_results, list) else audit_results
        idcols = [c for c in ("symbol", "timestamp", "feature_id", "check") if c in a]
        unique_audits = a.drop_duplicates()
        if unique_audits.duplicated(idcols).any():
            raise ValueError("conflicting duplicate audit comparisons")
        a = unique_audits
        hits = a.loc[a.check.isin(["pit","pit_raw"]) & a["passed"].eq(True)].groupby("feature_id").size()
        failing=a.loc[a["passed"].eq(False),"feature_id"]
        failures=failing.str.split("::",n=1).str[-1].value_counts()
        reg["pit_passes"] = reg.feature_id.map(hits).fillna(0).astype(int)
        # A failed feature is excluded throughout the joint registered family.
        # A successful audit still has to support the actual edition's values.
        reg["audit_mismatches"] = reg.feature_id.str.split("::",n=1).str[-1].map(failures).fillna(0).astype(int)
    usable = reg.pit_passes.gt(0) & reg.audit_mismatches.eq(0)
    for p in ["", "shuffle_"]:
        reg[p + "statistical_pass"] = (reg[p + "beats_noise"]
                           & reg[p + "years_same_sign"].ge(reg.years_required)
                           & reg[p + "coins_same_sign"].ge(3) & reg[p + "shift_retention"].ge(0.20))
        reg[p + "pass"] = reg[p + "statistical_pass"] & usable
    conditions = [reg.audit_mismatches.gt(0), reg.shift_retention.lt(0.2), reg.oos_folds.eq(0),
                  np.full(len(reg), n_null < 500), ~reg.beats_noise,
                  reg.years_same_sign.lt(reg.years_required), reg.coins_same_sign.lt(3),
                  reg.pit_passes.eq(0), reg.shift_retention.isna(), reg["pass"]]
    reg["reason"] = np.select(conditions,
        ["point-in-time or independent mismatch", "LEAK: shift loses more than 80%",
         "no finite OOS discrimination", "fewer than 500 valid pooled null scores",
         "global BH or positive OOS skill failed", "insufficient stable calendar years",
         "fewer than three stable coins", "missing finite point-in-time recomputation",
         "shift comparison unavailable", "all preregistered checks passed"], default="incomplete")
    reg["verdict"] = np.select([reg["pass"], reg.reason.isin([
        "no finite OOS discrimination", "fewer than 500 valid pooled null scores",
        "missing finite point-in-time recomputation", "shift comparison unavailable", "incomplete"])],
        ["KEEP", "UNSURE"], default="KILL")
    n_shuffle = int(reg.shuffle_pass.sum())
    summary = {"status": "UNRELIABLE" if n_shuffle > 0.01 * len(reg)
               else ("INSUFFICIENT_NULL" if min(n_null, n_shuffle_null) < 500 else "EVALUATED"),
               "candidates": len(reg), "null_scores": n_null, "shuffle_null_scores": n_shuffle_null,
               "keep": int(reg["pass"].sum()), "shuffled_keep": n_shuffle,
               "shuffled_fraction": n_shuffle / len(reg), "shift_leaks": int(reg.shift_retention.lt(0.2).sum()),
               "bull_luck": int(reg.bull_luck_flag.sum()), "pit_mismatch_candidates": int(reg.audit_mismatches.gt(0).sum()),
               "real_pass_waiting_for_pit": int((reg.statistical_pass & ~usable & reg.audit_mismatches.eq(0)).sum()),
               "shuffled_pass_waiting_for_pit": int((reg.shuffle_statistical_pass & ~usable & reg.audit_mismatches.eq(0)).sum())}
    reg["top_minus_bottom_decile_net_bp"] = reg.decile_net_bp
    return reg, summary


def _selftest():
    """Deterministic preflight; fixtures are synthetic and dated before the seal."""
    rng = np.random.default_rng(20261202)
    t = pd.date_range("2020-01-02", periods=750, freq="D", tz="UTC")
    y = rng.integers(0, 2, len(t))
    e = pd.DataFrame(dict(timestamp=t, label_end=t + pd.Timedelta(hours=2),
                          reverse=y, triple_win=1-y, net_bp=100*y-16))
    x = pd.DataFrame({"SYNTH_ORACLE": y.astype(float), "CONSTANT": np.ones(len(y))})
    r = score_batch(e, x, x.shift(), symbol="SYNTH", role="training", batch_id="preflight",
                    timeframe="1d", threshold="synthetic", target_year=2021)
    registry, atlas, summary = finalize(r)
    oracle = registry[(registry.feature_id == "SYNTH_ORACLE") & (registry.target == "reverse")].iloc[0]
    assert oracle.AUC == 1 and oracle.shift_retention < 0.2
    assert summary["candidates"] == 4 and len(atlas) == 16 and summary["null_scores"] == 100
    assert np.allclose(_bh([0.01, 0.04, 0.03, np.nan]), [0.04, 0.0533333333, 0.0533333333, 1])
    more = r[(~r.is_null)].copy()
    more["role"], more["symbol"] = "transfer", "UNSEEN"
    more["AUC"], more["raw_auc"] = 0, 0
    also, _, summary2 = finalize(pd.concat([r, more], ignore_index=True))
    assert summary == summary2 and np.allclose(registry.AUC, also.AUC)
    h = h2_counts(e.assign(pullback_speed_ratio=np.where(y, 2., .5), pullback_volume_ratio=.5),
                  symbol="SYNTH", timeframe="1d", threshold="synthetic", role="training")
    assert h.loc[h.regime == "fast", "reverses"].sum() == y.sum()
    print(json.dumps({"synthetic": True, **summary, "oracle_auc": oracle.AUC,
                      "oracle_shift_retention": oracle.shift_retention, "transfer_invariance": True},
                     sort_keys=True))


def _benchmark(rows, columns):
    """Time one synthetic, two-calendar-year sparse-1m event batch."""
    import time
    rng = np.random.default_rng(20261202)
    span = 2 * 365 * 24 * 60
    minutes = np.sort(rng.choice(span, rows, replace=False))
    t = pd.Timestamp("2020-01-01", tz="UTC") + pd.to_timedelta(minutes, unit="min")
    frame = rng.standard_normal((rows, columns), dtype=np.float32)
    x = pd.DataFrame(frame, columns=[f"bench_{i}" for i in range(columns)])
    y = (rng.standard_normal(rows) + frame[:, 0] * 0.1 > 0).astype(float)
    e = pd.DataFrame(dict(timestamp=t, label_end=t + pd.Timedelta(hours=4),
                          reverse=y, triple_win=rng.integers(0, 2, rows),
                          net_bp=rng.standard_normal(rows)*40-16))
    begin = time.monotonic()
    scored = score_batch(e, x, x.shift(), symbol="SYNTH", role="training", batch_id="benchmark",
                         timeframe="1m", threshold="synthetic", target_year=2021)
    print(json.dumps({"synthetic": True, "rows": rows, "candidates": columns,
                      "null_columns": max(50, math.ceil(columns/4)),
                      "scored_coin_years": 1, "targets": 2, "output_rows": len(scored),
                      "elapsed_seconds": round(time.monotonic()-begin, 3),
                      "folds_bytes": int(scored.memory_usage(deep=True).sum())}))


def _positive_control():
    """Prove an intentionally predictable synthetic process can clear all gates."""
    parts=[]
    idx=pd.date_range("2020-01-02",periods=5*365,freq="D",tz="UTC")
    for coin in range(3):
        rng=np.random.default_rng(20261202+coin)
        # A persistent exogenous state is visible before a noisy future outcome.
        state=np.mod(np.cumsum(rng.random(len(idx))<.09),2).astype(float)
        y=np.where(rng.random(len(idx))<.08,1-state,state)
        e=pd.DataFrame(dict(timestamp=idx,label_end=idx+pd.Timedelta(hours=4),
                            reverse=y,net_bp=100*y-16))
        for batch in range(10):
            fid="PERSISTENT_STATE" if batch==0 else f"DISTRACTOR_{batch}"
            x=pd.DataFrame({fid:state if batch==0 else rng.standard_normal(len(idx))})
            f=score_batch(e,x,x.shift(),symbol=f"SYNTH_{coin}",role="training",batch_id=f"block_{batch}",
                          timeframe="1d",threshold="synthetic",target_year=None)
            parts.append(f)
    evidence=pd.DataFrame([dict(feature_id=("PERSISTENT_STATE" if i==0 else f"DISTRACTOR_{i}"),
                          check="pit",passed=True) for i in range(10)])
    reg,_,out=finalize(pd.concat(parts,ignore_index=True),evidence)
    positive=reg[reg.feature_id=="PERSISTENT_STATE"].iloc[0]
    assert positive.verdict=="KEEP" and out["null_scores"]==500, (positive.to_dict(),out)
    broken=evidence.assign(passed=lambda d:d.feature_id!="PERSISTENT_STATE")
    blocked,_,_=finalize(pd.concat(parts,ignore_index=True),broken)
    assert blocked[blocked.feature_id=="PERSISTENT_STATE"].iloc[0].verdict=="KILL"
    print(json.dumps({"synthetic":True,"control":"persistent observed Markov state",
                      "null_scores":out["null_scores"],"real_keep":out["keep"],
                      "shuffled_keep":out["shuffled_keep"],"state_auc":positive.AUC,
                      "state_q":positive.q,"state_years":int(positive.years_same_sign),
                      "state_coins":int(positive.coins_same_sign),"state_shift_retention":positive.shift_retention,
                      "counterfactual_failed_PIT":"KILL"}))


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--benchmark", action="store_true")
    p.add_argument("--positive-control",action="store_true")
    p.add_argument("--rows", type=int, default=100_000)
    p.add_argument("--columns", type=int, default=32)
    args = p.parse_args()
    if args.benchmark:
        _benchmark(args.rows,args.columns)
    elif args.positive_control:
        _positive_control()
    else:
        _selftest()
