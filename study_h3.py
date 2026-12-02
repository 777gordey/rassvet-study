"""Descriptive H3 comparison on matching published decisions. No atlas candidates.

Runner CLI: study_h3.py --plan job.json --out directory
The plan is {"shards":[{"symbol":...,"role":"training","year":...,"version":...,
"manifest_sha256":...}, ...]}. Pass all available prior training years. Each
coin/year uses its v2 seconds edition. Minute anchors come from v2 when present,
otherwise the pinned v1 edition. Both arms use the minute decision's labels and
costed returns. No holdout, combination, parameter search or new decisions.
PC inventory: --inventory EVENTS_MANIFEST.csv --sha256 <merged manifest digest>
reads only metadata. A positive inventory count is only potential support.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sealed_data import guard
from study_score import EMBARGO, _codes, _metrics


HOLDOUT = {"BLESSUSDT", "COAIUSDT", "JCTUSDT", "UAIUSDT"}
KEY = ["timestamp", "threshold", "event_type", "direction"]
EVENTS = {"pullback_onset", "pullback_bounce", "cusum"}
TARGETS = ("reverse", "triple_win")
WINDOW = {"1m": 10, "15s": 40, "30s": 20}
METRICS = ("AUC", "IC", "decile_net_bp")


def feature(tf):
    return f"F_{tf}__SMA_DIST__n{WINDOW[tf]}"


def has_inputs(manifest, tf):
    if manifest.empty:
        return False
    kinds = manifest.loc[(manifest.timeframe == tf) & (manifest.rows > 0), "kind"]
    return {"features", "events"}.issubset(kinds)


def inventory(frame):
    training = frame.loc[frame.role.eq("training")]
    if set(training.symbol) & HOLDOUT:
        raise ValueError("held-out coin incorrectly classified as training")
    potential = {tf: 0 for tf in WINDOW if tf != "1m"}
    v2_training = 0
    for _, group in training.groupby(["symbol", "year"]):
        editions = {v: m for v, m in group.groupby("version")}
        v2 = editions.get("v2", pd.DataFrame())
        v2_training += not v2.empty
        if any(has_inputs(m, "1m") for m in editions.values()):
            for tf in potential:
                potential[tf] += int(has_inputs(v2, tf))
    return dict(training_members=len(training), training_coin_years=training.groupby(["symbol", "year"]).ngroups,
                v2_training_coin_years=v2_training, potential_coin_years_by_clock=potential,
                paired_decisions=0 if not any(potential.values()) else None,
                unsupported_catalog_windows={"1s": 600, "5s": 120})


def decisions(events, anchor):
    columns = KEY + (["label_end", "net_bp", *TARGETS] if anchor else [])
    e = events.loc[events.event_type.isin(EVENTS), columns].copy()
    if e.empty:
        return e
    e["timestamp"] = pd.to_datetime(e.timestamp, utc=True, errors="raise")
    if e[KEY].isna().any().any() or not e.direction.isin([-1, 1]).all():
        raise ValueError("invalid causal decision key")
    guard(e.timestamp.max())
    if anchor:
        e["label_end"] = pd.to_datetime(e.label_end, utc=True, errors="raise")
        if e.label_end.isna().any() or (e.label_end < e.timestamp).any():
            raise ValueError("invalid settlement boundary")
        guard(e.label_end.max())
        for target in TARGETS:
            if not e[target].dropna().isin([0, 1]).all():
                raise ValueError("non-binary label")
    e = e.drop_duplicates()
    if e.duplicated(KEY).any():
        raise ValueError("conflicting duplicate decision")
    return e


def feature_values(frame, tf):
    s = frame[feature(tf)]
    if not isinstance(s.index, pd.DatetimeIndex) or s.index.tz is None or s.index.hasnans:
        raise ValueError("missing feature close time")
    if len(s):
        guard(s.index.max())
    if s.index.has_duplicates:
        counts = s.groupby(level=0).nunique(dropna=False)
        if (counts > 1).any():
            raise ValueError("conflicting feature values at the same close")
        s = s[~s.index.duplicated()]
    return s


def paired(minute_events, second_events, minute_features, second_features, tf):
    # A preceding feature saved only because a *later* seconds event occurred
    # cannot qualify today's minute decision. Match contemporary causal keys.
    minute = decisions(minute_events, True)
    second = decisions(second_events, False)
    pair = minute.merge(second, on=KEY, how="inner", validate="one_to_one")
    pair["minute"] = pair.timestamp.map(feature_values(minute_features, "1m"))
    pair["seconds"] = pair.timestamp.map(feature_values(second_features, tf))
    finite = np.isfinite(pair[["minute", "seconds"]]).all(axis=1)
    return pair.loc[finite].copy(), dict(minute_decisions=len(minute), seconds_decisions=len(second),
                                         same_key=len(pair), finite_pair=int(finite.sum()))


def fold_rows(pairs, symbol, tf):
    """Same signed production AUC, IC and fee-adjusted decile spread for both arms."""
    if symbol in HOLDOUT:
        raise ValueError("holdout is outside H3 scope")
    rows = []
    for (threshold, kind), group in pairs.groupby(["threshold", "event_type"]):
        group = group.sort_values("timestamp")
        if group.duplicated(KEY).any():
            raise ValueError("an event appeared more than once across shards")
        t = pd.DatetimeIndex(group.timestamp)
        periods = t.tz_convert(None).to_period("Q")
        ends = pd.DatetimeIndex(group.label_end)
        for quarter in periods.unique():
            start = quarter.start_time.tz_localize("UTC")
            end = (quarter + 1).start_time.tz_localize("UTC")
            past = (t < start - EMBARGO) & (ends < start - EMBARGO)
            future = (t >= start) & (t < end) & (ends < end)
            for target in TARGETS:
                # Common target + net + both feature masks for both arms on BOTH
                # sides of the split. Report empty/class-degenerate folds as such.
                eligible = np.isfinite(group[target]) & np.isfinite(group.net_bp)
                tr, te = group.loc[past & eligible], group.loc[future & eligible]
                if not len(te):
                    continue
                row = dict(symbol=symbol, seconds_clock=tf, threshold=threshold, event_type=kind,
                           quarter=str(quarter), target=target, n_train=len(tr), n_test=len(te))
                outcomes = {("real", target): (tr[target].to_numpy(float), te[target].to_numpy(float))}
                net = te.net_bp.to_numpy(float)
                for arm in ("minute", "seconds"):
                    a, b = tr[arm].to_numpy(float), te[arm].to_numpy(float)
                    result = _metrics(a, b, outcomes, net, _codes(a), _codes(b), _codes(net),
                                      descriptive=True)["real", target]
                    for field in ("orientation", *METRICS, "n_top", "n_bottom"):
                        row[f"{arm}_{field}"] = result[field]
                for metric in METRICS:
                    row[f"delta_{metric}"] = row[f"seconds_{metric}"] - row[f"minute_{metric}"]
                rows.append(row)
    return pd.DataFrame(rows)


def summary(folds):
    summary_rows = []
    if not folds.empty:
        for (tf, target), g in folds.groupby(["seconds_clock", "target"]):
            for metric in METRICS:
                v = g[f"delta_{metric}"].dropna()
                summary_rows.append(dict(seconds_clock=tf, target=target, metric=metric,
                                         paired_folds=len(v), positive=int(v.gt(0).sum()),
                                         zero=int(v.eq(0).sum()), negative=int(v.lt(0).sum()),
                                         median_delta=v.median() if len(v) else np.nan))
    return pd.DataFrame(summary_rows, columns=["seconds_clock","target","metric","paired_folds",
                                              "positive","zero","negative","median_delta"])


def run_from_plan(job, root):
    """Runner only. Verify each manifest pin before reading even one matrix member."""
    from score_job import _sha, get_frame, manifest, manifest_path

    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    by_coin = {}
    for shard in job["shards"]:
        symbol, year, v = shard["symbol"], int(shard["year"]), shard["version"]
        if shard.get("role") != "training" or symbol in HOLDOUT or v not in {"v1", "v2"}:
            raise ValueError("invalid H3 scope")
        editions = by_coin.setdefault(symbol, {}).setdefault(year, {})
        if v in editions:
            raise ValueError("duplicate H3 input shard")
        editions[v] = shard
    coverage, fold_tables = [], []
    for symbol, years in by_coin.items():
        across = {tf: [] for tf in WINDOW if tf != "1m"}
        for year, editions in sorted(years.items()):
            sources = {}
            for v, shard in editions.items():
                m = manifest(symbol, v, year)
                if _sha(manifest_path(symbol, v, year), year) != shard.get("manifest_sha256"):
                    raise ValueError("H3 manifest SHA-256 mismatch")
                if (not m.empty and set(m.role) != {"training"}) or m.member.duplicated().any():
                    raise ValueError("unexpected source role or repeated member")
                sources[v] = m
            sec = sources.get("v2", pd.DataFrame())
            anchor = next((v for v in ("v2","v1") if has_inputs(sources.get(v, pd.DataFrame()), "1m")), None)
            minute_e = minute_f = None
            for tf in across:
                base = dict(symbol=symbol, year=year, seconds_clock=tf, minute_edition=anchor,
                            minute_manifest_sha256=editions[anchor]["manifest_sha256"] if anchor else None,
                            seconds_manifest_sha256=editions.get("v2", {}).get("manifest_sha256"))
                if not anchor or not has_inputs(sec, tf):
                    coverage.append(dict(**base, status="MISSING_MEMBER", same_key=0, finite_pair=0))
                    continue
                if minute_e is None:
                    minute_e = get_frame(sources[anchor], "1m", "events", KEY + ["label_end","net_bp",*TARGETS])
                    minute_f = get_frame(sources[anchor], "1m", "features", [feature("1m")])
                second_e = get_frame(sec, tf, "events", KEY)
                second_f = get_frame(sec, tf, "features", [feature(tf)])
                both, counts = paired(minute_e, second_e, minute_f, second_f, tf)
                if len(both) and (both.timestamp.dt.year != year).any():
                    raise ValueError("unscoped event year")
                coverage.append(dict(**base, status="OBSERVED" if len(both) else "NO_EXACT_SUPPORT", **counts))
                if len(both):
                    across[tf].append(both)
        for tf, chunks in across.items():
            if chunks:
                fold_tables.append(fold_rows(pd.concat(chunks, ignore_index=True), symbol, tf))
    table = pd.concat(fold_tables, ignore_index=True) if fold_tables else pd.DataFrame()
    table.to_parquet(root/"H3_PAIRED_FOLDS.parquet", index=False)
    summary(table).to_csv(root/"H3_PAIRED_SUMMARY.csv", index=False)
    pd.DataFrame(coverage, columns=["symbol","year","seconds_clock","minute_edition",
                                  "minute_manifest_sha256","seconds_manifest_sha256","status",
                                  "minute_decisions","seconds_decisions","same_key","finite_pair"]
                 ).to_csv(root/"H3_PAIRED_COVERAGE.csv", index=False)
    return {"training_coins":len(by_coin), "fold_rows":len(table), "comparable_auc_folds":
            int(table.delta_AUC.notna().sum()) if len(table) else 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--inventory", type=Path)
    mode.add_argument("--plan", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.inventory:
        with args.inventory.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if args.sha256 != digest:
                raise ValueError("merged inventory SHA-256 mismatch")
            stream.seek(0)
            result = inventory(pd.read_csv(stream))
            result["manifest_sha256"] = digest
    else:
        if args.out is None:
            parser.error("--plan requires --out")
        result = run_from_plan(json.loads(args.plan.read_text(encoding="utf-8-sig")), args.out)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
