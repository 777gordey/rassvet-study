"""Out-of-core reduction of STUDY score-release assets, never market archives.

python reduce_study.py --plan plan.json --out results
Plan: {"shards":[{"symbol":"BTCUSDT","year":2024,"version":"v1",
"folds":"<parquet location>", "audit":"<parquet location>", "h2":"<parquet location>"}]}
A location is a local path, the exact public STUDY release asset URL, an object
{"url":..., "sha256":...}, or a list of these. A joint plan may include both
v1 and v2 for a coin-year, once per version. Pass version="joint" and a
truthful night_complete flag for the final multiplicity family.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import time
from urllib.parse import urlparse

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests

from sealed_data import SEAL, guard
from study_score import _bh, _empirical_p, apply_gates


META = ["candidate_id", "feature_id", "family", "timeframe", "params", "definition_ref",
        "threshold", "target", "is_null", "role", "symbol", "year", "version"]
MEASURES = ("AUC", "IC", "decile_net_bp", "raw_auc", "shuffle_auc", "shift_auc",
            "shuffle_shift_auc", "shuffle_raw_auc")
PAIRS = (("paired_auc", "shift_auc"), ("shuffle_paired_auc", "shuffle_shift_auc"))


def _literal(s):
    return "'" + str(s).replace("'", "''") + "'"


def _parquet(paths):
    return "read_parquet([" + ",".join(_literal(p) for p in paths) + "],union_by_name=true)"


def _download(source, dest, end):
    if isinstance(source, dict):
        source, sha = source["url"], source.get("sha256")
    else:
        sha = None
    src = str(source)
    if src.lower().startswith(("http:", "https:")):
        url = urlparse(src)
        if (url.scheme != "https" or url.hostname != "github.com" or
                not url.path.startswith("/777gordey/rassvet-study/releases/download/") or
                url.username or url.password):
            raise ValueError("unapproved release URL")
        for attempt in range(5):
            guard(end)
            try:
                with requests.get(src, stream=True, timeout=(15, 120)) as response:
                    response.raise_for_status()
                    with dest.open("wb") as target:
                        for chunk in response.iter_content(2**20):
                            target.write(chunk)
                break
            except requests.RequestException:
                if attempt == 4:
                    raise
                time.sleep(2**attempt)
        path = dest
    else:
        path = Path(src).resolve(strict=True)
    guard(end)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if sha and digest.lower() != sha.lower():
        raise ValueError("release asset digest mismatch")
    return path, digest


def _locations(item):
    if item is None:
        return []
    return item if isinstance(item, list) else [item]


def _summation_sql():
    exprs = ["count(*) as fold_rows", "sum(n_test) as n_test"]
    for m in MEASURES:
        exprs.extend([f"sum({m}) as {m}_sum", f"count({m}) as {m}_n"])
    for a, b in PAIRS:
        cond = f"where {a} is not null and {b} is not null"
        exprs += [f"sum({a}) filter ({cond}) as {a}_original",
                  f"sum({b}) filter ({cond}) as {a}_later",
                  f"count(*) filter ({cond}) as {a}_n"]
    return ", ".join(exprs)


def _validate_shard(conn, raw, symbol, year):
    invalid = conn.execute(f"""
        select count(*) from {raw}
        where symbol is distinct from ? or year is distinct from ? or
              role not in ('training','transfer') or role is null or
              candidate_id is null or quarter not in (?, ?, ?, ?)
        """, [symbol, year, *(f"{year}Q{i}" for i in range(1, 5))]).fetchone()[0]
    duplicate = conn.execute(f"""
        select candidate_id from {raw}
        group by candidate_id, symbol, role, quarter having count(*) > 1 limit 1
        """).fetchone()
    roles = conn.execute(f"select count(distinct role) from {raw}").fetchone()[0]
    if invalid or duplicate or roles > 1:
        raise ValueError(f"{symbol} {year}: invalid={invalid}, duplicates={bool(duplicate)}, roles={roles}")


def compact_fold_shard(folds_path,output_path,*,symbol,year,version):
    """Freeze exact quarterly sufficient statistics once on the producing runner.

    The compact asset retains all real/null/shuffled and paired-lag counts and
    sums for one coin-year-version. Its receipt pins the original folds digest.
    """
    year=int(year)
    if year>SEAL.year:guard(f"{year}-12-31T23:59:59Z")
    guard(min(SEAL,pd.Timestamp(f"{year}-12-31T23:59:59Z")))
    folds_path=Path(folds_path);output_path=Path(output_path)
    with folds_path.open("rb") as f:source_sha=hashlib.file_digest(f,"sha256").hexdigest()
    rows=pq.ParquetFile(folds_path).metadata.num_rows
    if not rows:return None
    meta={"format":"study-sufficient-1","symbol":symbol,"year":year,"version":version,
          "source_sha256":source_sha,"source_rows":rows}
    dimensions=", ".join(META)
    with duckdb.connect() as con:
        con.execute("set threads=2");con.execute("set memory_limit='3GB'")
        raw=_parquet([folds_path])
        _validate_shard(con,raw,symbol,year)
        q=f"select *,{_literal(version)} as version from {raw}"
        con.execute(f"copy (select {dimensions},{_summation_sql()} from ({q}) group by {dimensions}) "
                    f"to {_literal(output_path)} (format parquet,compression zstd,"
                    f"kv_metadata {{study_compact:{_literal(json.dumps(meta,sort_keys=True))}}})")
    with output_path.open("rb") as f:sha=hashlib.file_digest(f,"sha256").hexdigest()
    return {**meta,"sha256":sha,"compact_rows":pq.ParquetFile(output_path).metadata.num_rows,
        "bytes":output_path.stat().st_size,"source_bytes":folds_path.stat().st_size}


def _verified_compact(con,row,unit,end):
    spec=row.get("compact")
    if not isinstance(spec,dict) or not spec.get("sha256") or not spec.get("source_sha256"):
        raise ValueError("compact and source pins are required")
    p,sha=_download(spec,unit/"sufficient.parquet",end)
    guard(end)
    pf=pq.ParquetFile(p)
    meta=json.loads((pf.metadata.metadata or {})[b"study_compact"])
    for k in ("symbol","year","version"):
        if str(meta[k])!=str(row[k]):raise ValueError(f"compact {k} mismatch")
    if meta["format"]!="study-sufficient-1" or meta["source_sha256"]!=spec["source_sha256"]:
        raise ValueError("compact source lineage mismatch")
    if isinstance(row.get("folds"),dict) and row["folds"].get("sha256") and row["folds"]["sha256"]!=meta["source_sha256"]:
        raise ValueError("independent folds pin differs from compact")
    raw=_parquet([p])
    n,bad,distinct=con.execute(f"""
        select sum(fold_rows),count(*) filter(where fold_rows not between 1 and 4 or
              AUC_n not between 0 and fold_rows or symbol is distinct from ? or
              year is distinct from ? or version is distinct from ?),count(distinct candidate_id)
        from {raw}
        """,[row["symbol"],row["year"],row["version"]]).fetchone()
    if int(n)!=int(meta["source_rows"]) or bad or distinct!=pf.metadata.num_rows:
        raise ValueError("invalid compact counts or repeated candidate")
    return raw,sha,meta


def _grouped_stability(conn, view, group, scope):
    column = "symbol" if group == "coins" else "year"
    return conn.execute(f"""
        with groups as (
            select candidate_id, {column},
                   sum(raw_auc_sum)/nullif(sum(raw_auc_n),0) as raw_auc,
                   sum(shuffle_raw_auc_sum)/nullif(sum(shuffle_raw_auc_n),0) as shuffle_auc
            from {view} where {scope} and not is_null group by candidate_id, {column}
        )
        select g.candidate_id,
            count(g.raw_auc) as {group}_available,
            count(*) filter (where g.raw_auc <> .5 and sign(g.raw_auc-.5) = sign(r.raw_auc-.5)) as {group}_same_sign,
            count(g.shuffle_auc) as shuffle_{group}_available,
            count(*) filter (where g.shuffle_auc <> .5 and sign(g.shuffle_auc-.5) = sign(r.shuffle_raw_auc-.5))
                   as shuffle_{group}_same_sign
        from groups g join global_reg r using(candidate_id) group by g.candidate_id
        """).df().set_index("candidate_id")


def _global(conn, view, audit):
    avg = ", ".join(f"sum({m}_sum)/nullif(sum({m}_n),0) as {m}" for m in MEASURES)
    paired = []
    for unshifted, _ in PAIRS:
        denom = f"(sum({unshifted}_original)-.5*sum({unshifted}_n))"
        numer = f"(sum({unshifted}_later)-.5*sum({unshifted}_n))"
        name = "shuffle_shift_retention" if unshifted.startswith("shuffle_") else "shift_retention"
        paired.append(f"case when {denom}>0 then {numer}/{denom} end as {name}")
    dimensions = ",".join(META[:9]+["version"])
    conn.execute(f"""
        create or replace temp table all_reg as
        select {dimensions}, {avg}, {', '.join(paired)},
               sum(AUC_n) as oos_folds, sum(n_test) as n_oos_events_with_feature
        from {view} where role='training' group by {dimensions}
        """)
    duplicates = conn.execute("select candidate_id from all_reg group by 1 having count(*)>1 limit 1").fetchone()
    if duplicates:
        raise ValueError("feature metadata or identity changed between shards")
    conn.execute("create or replace temp view global_reg as select * from all_reg where not is_null")
    reg = conn.execute("select * exclude(is_null) from global_reg order by candidate_id").df().set_index("candidate_id")
    if reg.empty:
        return reg.reset_index(), {"status": "NO_TRAINING_FOLDS", "keep": 0}
    null = conn.execute("select AUC,shuffle_auc from all_reg where is_null").df()
    n_null, n_shuf = int(null.AUC.notna().sum()), int(null.shuffle_auc.notna().sum())
    for p, col, n in [("", "AUC", n_null), ("shuffle_", "shuffle_auc", n_shuf)]:
        reg[p+"p"] = _empirical_p(reg[col], null[col])
        reg[p+"q"] = _bh(reg[p+"p"])
        reg[p+"beats_noise"] = (n >= 500) & reg[col].gt(.5) & reg[p+"q"].le(.05)
    for group in ["years", "coins"]:
        tab = _grouped_stability(conn, view, group, "role='training'")
        reg = reg.join(tab.fillna(0))
    available = conn.execute(f"""
        select version, timeframe, threshold, target, least(4,count(distinct year)) as years_required
        from {view} where role='training' and not is_null and n_test>0 group by all
        """).df().set_index(["version", "timeframe", "threshold", "target"])
    reg["years_required"] = available.years_required.reindex(pd.MultiIndex.from_frame(
        reg[["version", "timeframe", "threshold", "target"]])).fillna(0).to_numpy()
    transfer = _grouped_stability(conn, view, "coins", "role='transfer'")
    reg["transfer_coins_available"] = transfer.coins_available.reindex(reg.index).fillna(0)
    reg["transfer_coins_same_sign"] = transfer.coins_same_sign.reindex(reg.index).where(
        reg.transfer_coins_available.gt(0))
    reg, summary = apply_gates(reg, n_null, n_shuf, audit)
    return reg.reset_index(), summary


def _write_h2(frames, output):
    h = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    path = output / "HYPOTHESES_OWNER.md"
    heading = "# Owner hypotheses\n\n"
    if h.empty:
        path.write_text(heading + "H2 UNTESTED. No labelled pullback counts supplied.\n",
                        encoding="utf-8")
        return {"h2_strata": 0}
    if "event_type" not in h:
        h["event_type"]="unspecified"
    dims = ["version", "role", "symbol", "year", "timeframe", "threshold","event_type"]
    h = h[h.regime.isin(["slow_low", "fast"])].copy()
    if h.duplicated(dims+["regime"]).any():
        raise ValueError("duplicate H2 stratum")
    wide = h.pivot(index=dims, columns="regime", values=["n", "continues"])
    wide.columns = ["_".join(v) for v in wide.columns]
    for c in ["n_slow_low", "continues_slow_low", "n_fast", "continues_fast"]:
        if c not in wide:
            wide[c] = 0
    wide = wide.fillna(0).reset_index()
    for v in ["slow_low", "fast"]:
        wide["rate_"+v] = wide["continues_"+v] / wide["n_"+v].replace(0, np.nan)
    wide["rate_difference"] = wide.rate_slow_low-wide.rate_fast
    wide["verdict"] = np.select([wide.rate_difference.gt(0), wide.rate_difference.lt(0),
                                  wide.rate_difference.eq(0)], ["FOR","AGAINST","TIED"], default="UNTESTED")
    wide.to_csv(output/"H2_BY_COIN_YEAR_TIMEFRAME.csv", index=False)
    tr = wide[wide.role.eq("training")]
    counts = tr.verdict.value_counts().to_dict()
    cohorts = {k:g.verdict.value_counts().to_dict() for k,g in tr.groupby("event_type")}
    aggregate=tr.groupby(["version","timeframe","threshold","event_type"])[
        ["n_slow_low","continues_slow_low","n_fast","continues_fast"]].sum().reset_index()
    report_rows=["| Version | Clock | Swing | Observation | Slow & low continuations | Fast continuations | Difference (pp) | Direction |",
                 "|---|---|---|---|---:|---:|---:|---|"]
    for row in aggregate.itertuples(index=False):
        slow=row.continues_slow_low/row.n_slow_low if row.n_slow_low else np.nan
        fast=row.continues_fast/row.n_fast if row.n_fast else np.nan
        diff=slow-fast
        direction=("FOR" if diff>0 else "AGAINST" if diff<0 else "TIED" if diff==0 else "UNTESTED")
        pp=f"{100*diff:+.2f}" if np.isfinite(diff) else "unavailable"
        report_rows.append(f"| {row.version} | {row.timeframe} | {row.threshold} | {row.event_type} "
            f"| {int(row.continues_slow_low)}/{int(row.n_slow_low)} | {int(row.continues_fast)}/{int(row.n_fast)} "
            f"| {pp} | {direction} |")
    path.write_text(heading + "H2 compares closed pullback events. Strata are coin, year, timeframe "
        "threshold and event type. The onset cohort includes observations before a bounce. The "
        "bounce cohort is conditional on an initial recovery and does not include direct reversals. "
        "Slow and low means speed and volume ratios below one. Fast means speed ratio "
        "above one. Overlapping thresholds are reported separately. Counts describe occurrences "
        "and do not establish incremental profit.\n\n"
        + f"Training strata: FOR {counts.get('FOR',0)}, AGAINST {counts.get('AGAINST',0)}, "
          f"TIED {counts.get('TIED',0)}, UNTESTED {counts.get('UNTESTED',0)}.\n\n"
        + "Per-cohort direction counts: "+json.dumps(cohorts,sort_keys=True)+".\n\n"
        + "The table pools counts across coins and years within each displayed row.\n\n"
        + "\n".join(report_rows) + "\n\n"
        + "See H2_BY_COIN_YEAR_TIMEFRAME.csv for all event counts, both rates and differences.\n",
        encoding="utf-8")
    return {"h2_strata": len(tr), "h2_stratum_directions": counts,"h2_by_event_type":cohorts}


def reduce(plan, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    requested = plan["shards"]
    versions = {str(r["version"]) for r in requested}
    joint = plan.get("version") == "joint" or len(versions)>1
    if joint and versions.difference({"v1","v2"}):
        raise ValueError("unrecognized version in joint preregistered family")
    seen = set()
    audit, h2, receipts, failed, summaries = [], [], [], [], []
    with tempfile.TemporaryDirectory(dir=output) as work:
        work = Path(work)
        conn = duckdb.connect()
        conn.execute("set threads=2")
        conn.execute("set memory_limit='3GB'")
        conn.execute("set preserve_insertion_order=false")
        conn.execute(f"set temp_directory={_literal(work/'spill')}")
        compressed = work/"compact"
        compressed.mkdir()
        for i, row in enumerate(requested):
            symbol, year = row["symbol"], int(row["year"])
            version=str(row["version"])
            key = symbol, year, version
            if key in seen:
                raise ValueError("a coin-year-version would enter the reduction twice")
            seen.add(key)
            if year > SEAL.year:
                guard(f"{year}-12-31T23:59:59Z")
            end = row.get("period_end", min(SEAL, pd.Timestamp(f"{year}-12-31T23:59:59Z")))
            guard(end)
            with tempfile.TemporaryDirectory(dir=work) as unit:
                unit = Path(unit)
                try:
                    inputs, checks = {}, {}
                    compact_view=compact_problem=None
                    if row.get("compact"):
                        try:
                            compact_view,sha,cm=_verified_compact(conn,row,unit,end)
                            checks["compact"]=[sha]
                            checks["folds"]=[cm["source_sha256"]]
                        except Exception as exc:
                            compact_problem=f"{type(exc).__name__}: {exc}"
                    resources=("audit","h2") if compact_view else ("folds","audit","h2")
                    for kind in resources:
                        inputs[kind], checks[kind] = [], []
                        for j, src in enumerate(_locations(row.get(kind))):
                            path, digest = _download(src, unit/f"{kind}_{j}.parquet", end)
                            inputs[kind].append(path)
                            checks[kind].append(digest)
                    if not compact_view and not inputs["folds"]:
                        raise ValueError("no fold asset in shard")
                    guard(end)
                    v = _literal(version)
                    prefix = f"{v} || '::' || " if joint else ""
                    if compact_view:
                        raw=(f"(select * replace({prefix}candidate_id as candidate_id,"
                             f"{prefix}feature_id as feature_id) from {compact_view})")
                    else:
                        raw=_parquet(inputs["folds"])
                        _validate_shard(conn,raw,symbol,year)
                        raw=(f"(select * exclude(candidate_id,feature_id), {v} as version,"
                             f"{prefix}candidate_id as candidate_id,{prefix}feature_id as feature_id from {raw})")
                    local_extra = {}
                    for kind in ("audit","h2"):
                        if inputs[kind]:
                            guard(end)
                            files=[p for p in inputs[kind] if pq.ParquetFile(p).metadata.num_rows]
                            if not files:
                                continue
                            frame = conn.execute("select * from "+_parquet(files)).df()
                            if len(frame) and not frame.symbol.eq(symbol).all():
                                raise ValueError(f"{kind} has records for a different symbol")
                            if kind == "audit" and len(frame):
                                stamp = pd.to_datetime(frame.timestamp, utc=True)
                                guard(stamp.max())
                                if not (stamp.dt.year == year).all():
                                    raise ValueError("audit year mismatch")
                            if kind == "h2" and len(frame) and not frame.year.eq(year).all():
                                raise ValueError("H2 year mismatch")
                            frame["version"]=version
                            if joint and kind=="audit" and len(frame):
                                frame["feature_id"]=version+"::"+frame.feature_id.astype(str)
                            local_extra[kind] = frame
                    dest = compressed/f"shard_{i}.parquet"
                    dimensions = ", ".join(META)
                    agg=(f"select * from {raw}" if compact_view else
                         f"select {dimensions}, {_summation_sql()} from {raw} group by {dimensions}")
                    conn.execute(f"copy ({agg}) to {_literal(dest)} (format parquet,compression zstd)")
                    for kind, storage in (("audit",audit),("h2",h2)):
                        if kind in local_extra:
                            storage.append(local_extra[kind])
                    summaries.append(dest)
                    receipts.append({"ordinal": i, "symbol": symbol, "year": year,
                                     "version": row.get("version"), "sha256": checks,
                                     "compact_used":bool(compact_view),"compact_fallback_reason":compact_problem})
                except Exception as exc:
                    failed.append({"symbol": symbol, "year": year, "version": version,
                                   "error": f"{type(exc).__name__}: {exc}"})
        if not summaries:
            result = {"status": "NO_VERIFIED_SCORE_SHARDS", "keep": 0, "shards": 0,
                      "shards_requested": len(seen), "failed_shards": failed}
            (output/"STUDY_REDUCTION.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            return result
        view = _parquet(summaries)
        all_audit = pd.concat(audit, ignore_index=True).drop_duplicates() if audit else pd.DataFrame()
        registry, result = _global(conn, view, all_audit)
        scope="joint" if joint else next(iter(versions),"empty")
        finality=("FINAL_JOINT" if joint and plan.get("night_complete") is True
                  and not failed and len(receipts)==len(requested) else "PROVISIONAL")
        result.update(multiplicity_scope=scope,finality=finality)
        if not registry.empty:
            registry["ranking_scope"]=finality
        if joint and not registry.empty:
            registry["feature_id"]=registry.feature_id.str.split("::",n=1).str[1]
        result.update(shards=len(receipts), shards_requested=len(seen), failed_shards=failed,
                      compact_shards=sum(r["compact_used"] for r in receipts))
        result.update(_write_h2(h2, output))
        if len(all_audit):
            checks = all_audit.groupby("check")["passed"].agg(
                tested="count", passed=lambda x:x.eq(True).sum(), failed=lambda x:x.eq(False).sum())
            result["audit"] = json.loads(checks.to_json(orient="index"))
            if joint:
                all_audit["feature_id"]=all_audit.feature_id.str.split("::",n=1).str[1]
            all_audit.to_parquet(output/"AUDIT_COMPARISONS.parquet", index=False)
        if not registry.empty:
            registry.to_csv(output/"FEATURE_REGISTRY.csv", index=False)
            public = registry.drop(columns=[c for c in registry if c.startswith("transfer_")])
            sort = ["years_same_sign","coins_same_sign","decile_net_bp","AUC","candidate_id"]
            ranked = public.sort_values(sort, ascending=[False,False,False,False,True])
            pre_shift=ranked[ranked.oos_folds.gt(0)].head(50)
            pre_shift.to_csv(output/"ATTACK_TOP50_SHIFT.csv", index=False)
            # TOP is the requested descriptive ranking. Preserve the verdict
            # and segregate qualified candidates explicitly even when KEEP=0.
            eligible=ranked.oos_folds.gt(0)&ranked.shift_retention.ge(.2)&ranked.audit_mismatches.eq(0)
            top=ranked[eligible].head(100).copy()
            top["qualified_keep"]=top.verdict.eq("KEEP") & (result["status"]!="UNRELIABLE")
            top["ranking_interpretation"]=np.where(top.qualified_keep,"passes registered gates","descriptive only")
            top.to_csv(output/"REVERSAL_ATLAS_TOP.csv",index=False)
            result.update(top_rows=len(top),top_qualified_keep=int(top.qualified_keep.sum()))
            finite_pit=independent=raw_top=0
            if len(all_audit):
                finite=all_audit[all_audit.passed.notna()]
                finite_pit=len(finite[finite.check.isin(["pit","pit_raw"])].drop_duplicates(
                    ["version","symbol","timestamp","feature_id"]))
                full_refs=finite[finite.check=="independent_catalog"]
                independent=full_refs.feature_id.str.split("__",n=1).str[-1].nunique()
                direct=finite[finite.check=="pit_raw"][["version","feature_id"]].drop_duplicates()
                raw_top=len(pre_shift.merge(direct,on=["version","feature_id"]))
            result.update(distinct_feature_ids=int(registry.feature_id.nunique()),
                distinct_scored_feature_ids=int(registry.loc[registry.oos_folds.gt(0),"feature_id"].nunique()),
                distinct_kept_feature_ids=int(registry.loc[registry.verdict.eq("KEEP"),"feature_id"].nunique()),
                finite_unique_pit_triples=int(finite_pit),independent_catalog_formulas_tested=int(independent),
                top_shift_retention_measured=int(pre_shift.shift_retention.notna().sum()),
                top_shift_tested=int(pre_shift[["AUC","shift_auc"]].notna().all(axis=1).sum()),
                top_shift_candidates=len(pre_shift),top_raw_prefix_checked=int(raw_top))
            result["attack_coverage_complete"]=bool(finite_pit>=1000 and independent>=10
                and len(pre_shift)==50 and result["top_shift_tested"]==50
                and min(result["null_scores"],result["shuffle_null_scores"])>=500
                and raw_top==len(pre_shift) and result["shuffled_pass_waiting_for_pit"]==0
                and result["real_pass_waiting_for_pit"]==0)
            # The diagnostic table remains informative when no instrument clears
            # all gates. Its verdict column is preserved in each grouped export.
            breakdown = ranked[ranked.oos_folds.gt(0) & ranked.audit_mismatches.eq(0)
                               & ~ranked.shift_retention.lt(.2)].head(100)[["candidate_id","verdict"]]
            conn.register("breakdown", breakdown)
            fid_expr="split_part(v.feature_id,'::',2)" if joint else "v.feature_id"
            for group, filename in [("symbol","COIN"),("year","YEAR")]:
                grouped = conn.execute(f"""
                    select v.candidate_id, any_value({fid_expr}) as feature_id,any_value(v.version) as version,
                        any_value(v.timeframe) as timeframe, any_value(v.threshold) as threshold,
                        any_value(v.target) as target, any_value(b.verdict) as verdict, {group},
                        sum(v.AUC_n) as oos_folds, sum(n_test) as n_test,
                        sum(AUC_sum)/nullif(sum(AUC_n),0) as AUC,
                        sum(IC_sum)/nullif(sum(IC_n),0) as IC,
                        sum(decile_net_bp_sum)/nullif(sum(decile_net_bp_n),0) as decile_net_bp,
                        sum(raw_auc_sum)/nullif(sum(raw_auc_n),0) as raw_auc
                    from {view} v join breakdown b using(candidate_id) where role='training'
                    group by v.candidate_id, {group} order by v.candidate_id, {group}
                    """).df()
                grouped.to_csv(output/f"ATLAS_STABILITY_BY_{filename}.csv", index=False)
            need = registry[(registry.statistical_pass | registry.shuffle_statistical_pass)
                            & registry.pit_passes.eq(0) & registry.audit_mismatches.eq(0)]
            need[["version","feature_id","timeframe"]].drop_duplicates().to_csv(output/"PIT_FOLLOWUP.csv", index=False)
            # One row per coin-year and hypothesis. Fold macro averages and their
            # denominators are individually recoverable; no cross-coin weight is lost.
            averages = ", ".join(f"{m}_sum/nullif({m}_n,0) as {m}, {m}_n" for m in MEASURES)
            kept = ",".join(["split_part(feature_id,'::',2) as feature_id"
                    if joint and x=="feature_id" else x for x in META if x != "is_null"])
            conn.execute(f"copy (select {kept}, fold_rows,n_test,{averages} from {view} where not is_null) "
                         f"to {_literal(output/'REVERSAL_ATLAS_FULL.parquet')} (format parquet,compression zstd)")
            txt = "# Reversal atlas\n\n"
            txt += (f"Multiplicity scope: {scope}, {finality}. "
                    f"Coverage: {len(receipts)} / {len(seen)} requested coin-year-versions. "
                    f"Evaluated candidate–stratum–target combinations: {len(registry)}. "
                    f"KEEP: {result['keep']}. Shuffled KEEP: {result['shuffled_keep']}. "
                    f"Pooled control scores: {result['null_scores']}.\n\n")
            txt += (f"Shift retention below 20%: {result['shift_leaks']}. "
                    f"Fewer than three agreeing years or two agreeing coins: {result['bull_luck']}. "
                    f"Candidates with an audit mismatch: {result['pit_mismatch_candidates']}.\n\n")
            txt += (f"Distinct feature IDs with a finite OOS result: {result['distinct_scored_feature_ids']}. "
                    f"Distinct feature IDs represented in KEEP: {result['distinct_kept_feature_ids']}. "
                    f"Finite, unique point-in-time comparisons: {finite_pit}/1000. "
                    f"Independently recomputed full-catalog formulas: {independent}/10. "
                    f"Full raw-input checks for the top candidate rows: {raw_top}/{len(pre_shift)}.\n\n")
            txt += ("FEATURE_REGISTRY.csv contains global multiplicity-adjusted results. "
                    "REVERSAL_ATLAS_FULL.parquet contains coin-year metrics and valid-fold counts. "
                    "REVERSAL_ATLAS_TOP.csv lists up to 100 measured shift-surviving rows in stability order; qualified_keep identifies rows passing all registered gates. "
                    "ATTACK_TOP50_SHIFT.csv is the pre-exclusion ranking for the shift test. "
                    "PIT_FOLLOWUP.csv lists candidates still awaiting direct truncated-input checks.\n")
            (output/"REVERSAL_ATLAS.md").write_text(txt, encoding="utf-8")
        conn.close()
        if plan.get("cycle_expected_years"):
            from study_cycles import run_from_verified
            try:
                result["cycles"]=run_from_verified(summaries,all_audit,receipts,plan["cycle_expected_years"],output)
            except Exception as exc:
                result["cycle_diagnostic_gap"]=f"{type(exc).__name__}: {exc}"
    (output/"REDUCTION_INPUTS.json").write_text(json.dumps(receipts, indent=2), encoding="utf-8")
    (output/"STUDY_REDUCTION.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _selftest():
    from study_score import finalize, h2_counts, score_batch
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent.parent) as tmp:
        tmp = Path(tmp)
        rand = np.random.default_rng(20261202)
        t = pd.date_range("2020-01-02", periods=750, freq="D", tz="UTC")
        y = rand.integers(0, 2, len(t))
        e = pd.DataFrame(dict(timestamp=t, label_end=t+pd.Timedelta(hours=4),
                              reverse=y, triple_win=1-y, net_bp=100*y-16))
        x = pd.DataFrame({"SYNTH_ORACLE": y.astype(float), "CONSTANT": 1.0})
        f = score_batch(e, x, x.shift(), symbol="SYNTH", role="training", batch_id="preflight",
                        timeframe="1d", threshold="synthetic", target_year=2021)
        h = h2_counts(e.assign(pullback_speed_ratio=np.where(y, 2., .5),pullback_volume_ratio=.5),
                      symbol="SYNTH",role="training",timeframe="1d",threshold="synthetic",target_year=2021)
        f.to_parquet(tmp/"f.parquet"); h.to_parquet(tmp/"h.parquet")
        args = {"shards":[{"symbol":"SYNTH","year":2021,"version":"synthetic",
                           "folds":str(tmp/"f.parquet"),"h2":str(tmp/"h.parquet")}]}
        result = reduce(args, tmp/"out")
        expected, _, check = finalize(f)
        assert result["shards"] == 1, result
        assert all(result[k] == v for k,v in check.items()), (result,check)
        got = pd.read_csv(tmp/"out"/"FEATURE_REGISTRY.csv").set_index("candidate_id")
        expected = expected.set_index("candidate_id").loc[got.index]
        for col in expected.select_dtypes(include=np.number):
            assert np.allclose(got[col],expected[col],equal_nan=True), col
        assert got.verdict.equals(expected.verdict)
        shards=[dict(args["shards"][0],version=v) for v in ("v1","v2")]
        merged=reduce({"version":"joint","night_complete":True,"shards":shards},tmp/"joint")
        jr=pd.read_csv(tmp/"joint"/"FEATURE_REGISTRY.csv")
        assert merged["candidates"]==2*len(got) and merged["null_scores"]==200,merged
        assert jr.candidate_id.is_unique and jr.feature_id.nunique()==2
        assert set(jr.version)=={"v1","v2"} and merged["finality"]=="FINAL_JOINT"
        from pit_followup import plan_followup
        jobs=plan_followup(tmp/"joint",{"version":"joint","shards":shards})
        assert len(jobs["jobs"])==2 and sum(len(r["targets"]) for r in jobs["jobs"])==4,jobs
        compact_shards=[]
        for shard in shards:
            path=tmp/f"compact_{shard['version']}.parquet"
            meta=compact_fold_shard(tmp/"f.parquet",path,symbol="SYNTH",year=2021,version=shard["version"])
            compact_shards.append(dict(shard,folds=str(tmp/"intentionally_absent_raw.parquet"),
                                       compact={"url":str(path),"sha256":meta["sha256"],
                                                "source_sha256":meta["source_sha256"]}))
        small=reduce({"version":"joint","night_complete":True,"shards":compact_shards},tmp/"small")
        sr=pd.read_csv(tmp/"small"/"FEATURE_REGISTRY.csv")
        pd.testing.assert_frame_equal(jr,sr,check_exact=True)
        assert small["compact_shards"]==2
        print(json.dumps({"synthetic":True,"ram_vs_disk_parity":True,"rows":len(got),
                          "null_scores":result["null_scores"],"h2_strata":result["h2_strata"],
                          "joint_candidates":merged["candidates"],"joint_null":merged["null_scores"],
                          "raw_followup_jobs":len(jobs["jobs"]),"compact_exact_parity":True,
                          "shard_bytes":[meta["source_bytes"],meta["bytes"]]}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--selftest", action="store_true")
    args = p.parse_args()
    if args.selftest:
        _selftest()
    else:
        if not args.plan or not args.out:
            p.error("--plan and --out are required for reduction")
        result = reduce(json.loads(args.plan.read_text(encoding="utf-8-sig")), args.out)
        print(json.dumps({k:v for k,v in result.items() if k != "failed_shards"}, sort_keys=True))
