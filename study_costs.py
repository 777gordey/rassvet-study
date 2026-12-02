"""Observed outcomes at 1-minute, 1% pullback onsets in pinned training v1 matrices.

run_from_plan({"shards":[{"role":"training","symbol":"BTCUSDT","year":2024,
"version":"v1","manifest_sha256":"..."}]}, output_directory) writes
EVENT_COST_DIAGNOSTIC.csv and returns its pooled row. CLI: --plan JSON --out DIR.
Each event carries its original direction and 60m, 1-sigma barrier return.
The conditional maker column assumes exactly the same fill as the taker label.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests

from sealed_data import guard


HOLDOUT = {"BLESSUSDT", "COAIUSDT", "JCTUSDT", "UAIUSDT"}
TAKER_BP, MAKER_BP = 16.0, 4.0
REQUIRED = {"timestamp","resolution","label_end","direction","event_type",
            "threshold","net_bp","reverse","triple_win"}
ADDITIVE = ("minute_event_members","n_source_rows","n_matching_rows","n_exact_duplicates",
            "n_events","n_net","n_win","n_loss","n_flat","n_known_swing","n_continue",
            "n_funding_flag_known","n_funding_flag_missing","sum_net","sum_win","sum_loss")
DESCRIPTION = "Descriptive directional barrier event outcomes; overlapping events; no portfolio or execution simulation."


def _scope(shards):
    seen = set()
    for row in shards:
        symbol, year = row["symbol"], row["year"]
        if (row.get("role") != "training" or row.get("version") != "v1" or symbol in HOLDOUT
                or not re.fullmatch(r"[A-Z0-9]+USDT", str(symbol))
                or isinstance(year, bool) or not re.fullmatch(r"20\d{2}", str(year))
                or not 2019 <= int(year) <= 2025):
            raise ValueError("cost diagnostic requires only identified training v1 shards")
        key = (symbol, int(year))
        if key in seen or not re.fullmatch(r"[0-9a-f]{64}", str(row.get("manifest_sha256",""))):
            raise ValueError("duplicate or unpinned cost diagnostic shard")
        seen.add(key)


@contextmanager
def _private_member(row, scratch):
    """Download only the verified member range; the private temporary closes on every exit."""
    from matrix import bound
    from score_job import validate_member_lineage

    validate_member_lineage(row)
    year_end = bound(int(row.year))
    guard(year_end)
    offset, length = int(row.byte_offset), int(row.byte_length)
    last = offset + length - 1
    with tempfile.TemporaryFile(dir=scratch) as dest:
        for attempt in range(5):
            try:
                guard(year_end)
                dest.seek(0)
                dest.truncate()
                digest = hashlib.sha256()
                n = 0
                with requests.get(row.asset_url, headers={"Range":f"bytes={offset}-{last}",
                                  "Accept-Encoding":"identity"}, stream=True, timeout=(15,120),
                                  params={"retry":time.time_ns()} if attempt >= 2 else None) as response:
                    response.raise_for_status()
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range",""))
                    if (response.status_code != 206 or not match or
                            tuple(map(int, match.groups()[:2])) != (offset,last) or int(match[3]) <= last):
                        raise ValueError("server returned a different asset range")
                    for buffer in response.iter_content(chunk_size=2**20):
                        n += len(buffer)
                        if n > length:
                            raise ValueError("member stream exceeded signed length")
                        dest.write(buffer)
                        digest.update(buffer)
                if n != length or digest.hexdigest() != row.sha256:
                    raise ValueError("cost diagnostic member hash/length mismatch")
                break
            except (OSError, requests.RequestException, ValueError):
                if attempt == 4:
                    raise
                time.sleep(2**attempt)
        dest.seek(0)
        guard(year_end)
        yield pq.ParquetFile(dest)


def _select(frame, year):
    if not REQUIRED.issubset(frame.columns) or not frame.columns.is_unique:
        raise ValueError("cost source lacks unique complete training event schema")
    frame = frame.loc[frame.event_type.eq("pullback_onset") & frame.threshold.eq("1pct")].copy()
    if frame.empty:
        return frame
    for col in ("timestamp", "resolution", "label_end"):
        if not isinstance(frame[col].dtype, pd.DatetimeTZDtype) or frame[col].isna().any():
            raise ValueError("missing or unzoned training decision/settlement")
        guard(frame[col].max())
    if ((frame.timestamp.dt.year != year).any() or (frame.resolution < frame.timestamp).any()
            or (frame.label_end < frame.resolution).any() or not frame.direction.isin([-1,1]).all()):
        raise ValueError("incorrect event shard, direction or settlement")
    return frame


def summarize_shard(frames, year, n_members):
    counts = dict.fromkeys(ADDITIVE, 0)
    counts["minute_event_members"] = n_members
    matching = []
    schema = None
    for frame in frames:
        counts["n_source_rows"] += len(frame)
        part = _select(frame, year)
        if not part.empty:
            if schema is not None and set(part.columns) != set(schema):
                raise ValueError("event schema changed inside annual shard")
            schema = list(part.columns)
            matching.append(part)
    if not matching:
        return counts
    # Keep every original event column through duplicate checks, including flags
    # and speed/volume measurements that are not required for cost arithmetic.
    all_rows = pd.concat(matching, ignore_index=True)
    unique = all_rows.drop_duplicates()
    if unique.timestamp.duplicated().any():
        raise ValueError("conflicting 1pct pullback onsets at the same symbol/time")
    net = pd.to_numeric(unique.net_bp, errors="raise")
    if np.isinf(net).any() or not unique.reverse.dropna().isin([0,1]).all():
        raise ValueError("invalid cost or swing outcome")
    if not unique.triple_win.dropna().isin([0,1]).all():
        raise ValueError("invalid stored win indicator")
    valid = net.notna()
    if not unique.loc[valid,"triple_win"].eq(net[valid] > 0).fillna(False).all():
        raise ValueError("stored win differs from the sign of the original net return")
    positive = net[net>0]
    loss = net[net<0]
    counts.update(n_matching_rows=len(all_rows), n_exact_duplicates=len(all_rows)-len(unique),
                  n_events=len(unique), n_net=int(valid.sum()), n_win=len(positive),
                  n_loss=len(loss), n_flat=int((net==0).sum()),
                  n_known_swing=int(unique.reverse.notna().sum()), n_continue=int(unique.reverse.eq(0).sum()),
                  sum_net=math.fsum(net[valid]), sum_win=math.fsum(positive), sum_loss=math.fsum(loss))
    if "funding_missing" in unique:
        flag = unique["funding_missing"].dropna()
        if not flag.isin([0,1]).all():
            raise ValueError("invalid decision-time funding flag")
        counts.update(n_funding_flag_known=len(flag), n_funding_flag_missing=int(flag.sum()))
    return counts


def _row(counts, **identity):
    def divide(total, denominator):
        return total / denominator if denominator else np.nan

    mean = divide(counts["sum_net"], counts["n_net"])
    return dict(**identity, **{k:v for k,v in counts.items() if not k.startswith("sum_")},
                win_rate=divide(counts["n_win"],counts["n_net"]),
                mean_taker_net_bp=mean, mean_pre_fee_post_funding_bp=mean+TAKER_BP,
                mean_conditional_maker_net_bp=mean+TAKER_BP-MAKER_BP,
                mean_positive_taker_net_bp=divide(counts["sum_win"],counts["n_win"]),
                mean_loss_taker_net_bp=divide(counts["sum_loss"],counts["n_loss"]),
                continuation_rate=divide(counts["n_continue"],counts["n_known_swing"]),
                interpretation=DESCRIPTION)


def run_from_plan(job, root):
    """Stream signed inputs on a runner; produce the report only after all pass."""
    shards = job["shards"]
    _scope(shards)
    from score_job import _sha, manifest, manifest_path

    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    rows, pieces = [], []
    for shard in shards:
        symbol, year = shard["symbol"], int(shard["year"])
        m = manifest(symbol, "v1", year)
        pin = shard["manifest_sha256"]
        if _sha(manifest_path(symbol, "v1", year), year) != pin:
            raise ValueError("cost diagnostic manifest SHA-256 mismatch")
        if not m.empty and (set(m.role) != {"training"} or m.member.duplicated().any()):
            raise ValueError("training role or member identity mismatch")
        selected = m.loc[(m.timeframe=="1m") & (m.kind=="events")]

        def batches():
            for record in selected.itertuples(index=False):
                with _private_member(record, root) as parquet:
                    if parquet.metadata.num_rows != int(record.rows):
                        raise ValueError("cost diagnostic member row count mismatch")
                    for b in parquet.iter_batches(batch_size=65536):
                        yield b.to_pandas()

        stats = summarize_shard(batches(), year, len(selected))
        pieces.append(stats)
        rows.append(_row(stats, scope="SYMBOL_YEAR", symbol=symbol, year=year, manifest_sha256=pin))
    sums = {k:(math.fsum(p[k] for p in pieces) if k.startswith("sum_") else sum(p[k] for p in pieces))
            for k in ADDITIVE}
    pooled = _row(sums, scope="POOLED", symbol="ALL", year=None, manifest_sha256=None)
    rows.append(pooled)
    report = pd.DataFrame(rows)
    report["year"] = report.year.astype("Int64")
    target = root/"EVENT_COST_DIAGNOSTIC.csv"
    temp = target.with_suffix(".tmp")
    report.to_csv(temp, index=False)
    temp.replace(target)
    return {k:(None if pd.isna(v) else v) for k,v in pooled.items()}


def selftest():
    times = pd.date_range("2024-01-01", periods=5, freq="min", tz="UTC")
    e = pd.DataFrame(dict(timestamp=times, resolution=times, label_end=times+pd.Timedelta(hours=4),
                     event_type=["pullback_onset"]*4+["pullback_bounce"],
                     threshold=["1pct"]*4+["0.3pct"],direction=[1,-1,1,-1,1],
                     net_bp=[4.,-10.,0.,np.nan,25.],triple_win=[1,0,0,0,1],
                     reverse=[0,1,0,np.nan,1],funding_missing=[0,1,np.nan,0,1],extra=[0]*5))
    stats = summarize_shard([e.iloc[:2], e.iloc[1:]],2024,2)
    row = _row(stats)
    assert (row["n_events"],row["n_net"],row["n_flat"],row["n_exact_duplicates"]) == (4,3,1,1)
    assert (row["win_rate"],row["mean_taker_net_bp"],row["mean_pre_fee_post_funding_bp"],
            row["mean_conditional_maker_net_bp"],row["mean_positive_taker_net_bp"],
            row["mean_loss_taker_net_bp"],row["continuation_rate"]) == (1/3,-2.,14.,10.,4.,-10.,2/3)
    assert (_row(summarize_shard([e.iloc[4:]],2024,1))["n_events"] == 0
            and row["n_funding_flag_known"]==3 and row["n_funding_flag_missing"]==1)
    try:
        summarize_shard([e,e.iloc[:1].assign(extra=7)],2024,2)
    except ValueError:
        pass
    else:
        raise AssertionError("conflicting duplicate passed")
    for symbol, role, version in (("JCTUSDT","training","v1"),("BTCUSDT","transfer","v1"),
                                  ("BTCUSDT","training","v2")):
        try:
            _scope([dict(symbol=symbol,year=2024,role=role,version=version,manifest_sha256="0"*64)])
        except ValueError:
            continue
        raise AssertionError("out-of-scope input passed")
    print("PASS: fixed fee arithmetic, event support, continuation, funding flags, exact-row and conflict handling, holdout and edition denial.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--selftest", action="store_true")
    cli.add_argument("--plan", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    if args.selftest:
        selftest()
    elif args.plan and args.out:
        print(json.dumps(run_from_plan(json.loads(args.plan.read_text(encoding="utf-8-sig")),args.out),
                         allow_nan=False))
    else:
        cli.error("choose --selftest or --plan JSON --out DIR")
