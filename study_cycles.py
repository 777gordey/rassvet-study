"""Reconstruct the two frozen minute-edition cycles from verified score partitions.

Runner integration (inside reduce_study.reduce, while its temporary files exist):
run_from_verified(summaries, all_audit, receipts, expected_years, output).
Pass the ordered compact paths and corresponding native reducer receipts together.
expected_years maps each official training symbol to its eligible preseal ingest
years and must come from the complete ingest inventory, independently of scores.
No new score fits, feature candidates, signatures or market reads.
"""
import hashlib
import json
from pathlib import Path
import re

import duckdb
import pandas as pd

from reduce_study import _global, _parquet
from sealed_data import SEAL, guard


CORE = ("BTCUSDT","ETHUSDT","BNBUSDT","XRPUSDT","TRXUSDT","LINKUSDT","ZECUSDT",
        "DOGEUSDT","SOLUSDT","WLDUSDT","1000PEPEUSDT","SUIUSDT","1000BONKUSDT",
        "ORDIUSDT","WIFUSDT","ENAUSDT","EIGENUSDT","HYPEUSDT")
EXTRA = ("MYXUSDT","HUSDT","PUMPUSDT","AGTUSDT","DOODUSDT","SPXUSDT","BIOUSDT","JELLYJELLYUSDT")
SE_REASON = ("Quarter folds and annual sufficient statistics do not preserve per-event UTC days, "
             "paired scores/labels and corresponding controls needed to recompute day-block KEEP draws. "
             "No day-resampled KEEP draws are stored.")


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",",":")).encode()).hexdigest()


def _source_map(paths, receipts):
    if len(paths) != len(receipts):
        raise ValueError("compact partitions and reducer receipts differ in length")
    outputs = {}
    for path, receipt in zip(paths, receipts):
        if receipt["version"] != "v1":
            continue
        symbol, year = receipt["symbol"], int(receipt["year"])
        if symbol not in CORE + EXTRA or not 2019 <= year <= SEAL.year:
            raise ValueError("non-training or out-of-period v1 source in cycle input")
        key = (symbol, year)
        if key in outputs:
            raise ValueError("duplicate training coin/year")
        hashes = receipt["sha256"]
        pins = hashes.get("folds", []) + hashes.get("audit", [])
        if not hashes.get("folds") or not hashes.get("audit") or not all(
                re.fullmatch(r"[a-f0-9]{64}", str(pin)) for pin in pins):
            raise ValueError("missing verified folds or audit asset digest")
        guard(min(SEAL,pd.Timestamp(f"{year}-12-31T23:59:59Z")))
        outputs[key] = (Path(path).resolve(strict=True), receipt)
    return outputs


def _attacks(registry, state, audit):
    sort = ["years_same_sign","coins_same_sign","decile_net_bp","AUC","candidate_id"]
    top = registry[registry.oos_folds.gt(0)].sort_values(sort, ascending=[False]*4+[True]).head(50)
    finite = audit[audit.passed.notna()] if len(audit) else audit
    triples = independent = direct = 0
    if len(finite):
        triples = len(finite.loc[finite.check.isin(["pit","pit_raw"])].drop_duplicates(
            ["symbol","timestamp","feature_id"]))
        formula = finite.loc[finite.check.eq("independent_catalog"), "feature_id"]
        independent = formula.str.split("__",n=1).str[-1].nunique()
        direct = int(top.feature_id.isin(finite.loc[finite.check.eq("pit_raw"), "feature_id"]).sum())
    return (len(top) == 50 and triples >= 1000 and independent >= 10 and direct == len(top)
            and top[["AUC","shift_auc"]].notna().all(axis=1).all()
            and min(state["null_scores"],state["shuffle_null_scores"]) >= 500
            and state["real_pass_waiting_for_pit"] == state["shuffled_pass_waiting_for_pit"] == 0)


def run_from_verified(paths, audit, receipts, expected_years, output):
    """Return a receipt and write CYCLE_TABLE.csv and CYCLE_RECEIPT.json on runner."""
    partitions = _source_map(paths, receipts)
    if expected_years is None:
        expected_years = {}
    unexpected_symbols = set(expected_years).difference(CORE + EXTRA)
    if unexpected_symbols:
        raise ValueError("expected years include non-training symbols")
    expected = {}
    for symbol, years in expected_years.items():
        yy = tuple(int(y) for y in years)
        if not yy or len(yy) != len(set(yy)) or not all(2019 <= y <= SEAL.year for y in yy):
            raise ValueError("unverified or duplicate years in official training calendar")
        expected[symbol] = sorted(yy)
    if any(s in expected and y not in expected[s] for s,y in partitions):
        raise ValueError("verified partition is absent from expected ingest calendar")

    rows = []
    with duckdb.connect() as conn:
        conn.execute("set threads=2")
        conn.execute("set memory_limit='3GB'")
        for label, cohort in (("CORE18_V1",CORE),("OFFICIAL26_V1",CORE+EXTRA)):
            keys = sorted(k for k in partitions if k[0] in cohort)
            wanted = {(s,y) for s in cohort for y in expected.get(s, [])}
            unknown_calendar = sorted(set(cohort).difference(expected))
            missing = sorted(wanted.difference(keys))
            complete = not unknown_calendar and not missing and set(keys) == wanted
            sample = dict(cycle=label, training_coins_expected=len(cohort),
                          training_coins_verified=len({s for s,_ in keys}), verified_partitions=len(keys),
                          expected_partitions=len(wanted) if not unknown_calendar else None,
                          missing_partitions=json.dumps(missing), unknown_calendar=json.dumps(unknown_calendar),
                          all_expected_partitions=complete, observed_keep_features=None,
                          observed_keep_combinations=None, cycle_keep_features=None, delta_from_core=None,
                          candidate_gate_status=None, attack_coverage_complete=False,
                          day_block_keep_se=None, no_progress=None, metric_status="NO_VERIFIED_PARTITIONS")
            rows.append(sample)
            if not keys:
                continue
            source = _parquet([partitions[k][0] for k in keys])
            # A final joint reducer prefixes v1:: and v2:: identifiers. Undo
            # exactly the edition prefix before applying the original v1 gates.
            conn.execute(f"""create or replace temp view cycle_scope as
                select * replace(regexp_replace(candidate_id,'^v1::','') as candidate_id,
                                 regexp_replace(feature_id,'^v1::','') as feature_id)
                from {source}""")
            found = conn.execute("select distinct symbol,year,version,role from cycle_scope").fetchall()
            if any((s,int(y)) not in keys or v != "v1" or role != "training" for s,y,v,role in found):
                raise ValueError("cycle source rows contradict verified receipt identity")
            a = pd.DataFrame() if audit is None else audit
            if len(a):
                a = a.loc[a.version.eq("v1") & a.symbol.isin(cohort)].copy()
                if len(a):
                    stamp = pd.to_datetime(a.timestamp, utc=True, errors="raise")
                    guard(stamp.max())
                    if not set(zip(a.symbol, stamp.dt.year)).issubset(keys):
                        raise ValueError("PIT comparison lacks a matching verified training shard")
                    a["feature_id"] = a.feature_id.str.replace(r"^v1::","",regex=True)
            reg, native = _global(conn, "cycle_scope", a)
            sample["candidate_gate_status"] = native["status"]
            if reg.empty:
                sample["metric_status"] = "NO_TRAINING_FOLDS"
                continue
            keep = reg.loc[reg.verdict.eq("KEEP"),"feature_id"].nunique()
            attacks = bool(_attacks(reg,native,a))
            sample.update(observed_keep_features=int(keep), observed_keep_combinations=native["keep"],
                          measured_candidates=native["candidates"], null_scores=native["null_scores"],
                          shuffled_null_scores=native["shuffle_null_scores"], shuffled_keep=native["shuffled_keep"],
                          shuffled_fraction=native["shuffled_fraction"],
                          real_pit_pending=native["real_pass_waiting_for_pit"],
                          shuffled_pit_pending=native["shuffled_pass_waiting_for_pit"],
                          attack_coverage_complete=attacks,
                          metric_status=("PARTIAL_SOURCE_COVERAGE" if not complete else
                                         native["status"] if native["status"]!="EVALUATED" else
                                         "INCOMPLETE_ATTACK_COVERAGE" if not attacks else "MEASURED"))
            if sample["metric_status"] == "MEASURED":
                sample["cycle_keep_features"] = int(keep)
    if all(r["cycle_keep_features"] is not None for r in rows):
        rows[1]["delta_from_core"] = rows[1]["cycle_keep_features"] - rows[0]["cycle_keep_features"]
    receipt = dict(cycles=rows, known_core18=list(CORE), official_extra8=list(EXTRA),
                   interpretation="Retrospective v1 cycle snapshots; separate from the final whole-night multiplicity family.",
                   expected_years_sha256=_digest(expected),
                   verified_v1_inputs_sha256=_digest([partitions[k][1] for k in sorted(partitions)]),
                   day_block_keep_se_status="NOT_IDENTIFIED", day_block_keep_se_reason=SE_REASON,
                   early_stop_evaluated=False, repeated_categories_skipped_by_this_test=0)
    out = Path(output)
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out/"CYCLE_TABLE.csv",index=False)
    (out/"CYCLE_RECEIPT.json").write_text(json.dumps(receipt,indent=2,allow_nan=False),encoding="utf-8")
    return receipt


def _selftest():
    import tempfile
    import numpy as np
    from reduce_study import MEASURES, PAIRS

    n = 1150
    ids = ["F_1m__A__n"+str(i) if i<50 else "NOISE__"+str(i) for i in range(n)]
    base = pd.DataFrame(dict(candidate_id=["v1::"+i+"/threshold/target" for i in ids],
                        feature_id=["v1::"+i for i in ids], family="A",timeframe="1m",params="p",
                        definition_ref="SYNTH",threshold="1pct",target="reverse",
                        is_null=np.arange(n)>=50,role="training",year=2021,version="v1",
                        fold_rows=1,n_test=10))
    for metric in MEASURES:
        base[metric+"_n"]=1
        base[metric+"_sum"]=.5
    for p,_ in PAIRS:
        base[p+"_original"]=.6
        base[p+"_later"]=.6
        base[p+"_n"]=1
    base.loc[:49,"AUC_sum"]=.48
    base.loc[:49,"raw_auc_sum"]=.48
    base.loc[:49,"shift_auc_sum"]=.48
    paths,receipts=[],[]
    audit=[dict(symbol=CORE[0],feature_id="v1::"+ids[i%50],version="v1",check="pit_raw",passed=True,
                timestamp=pd.Timestamp("2021-01-01",tz="UTC")+pd.Timedelta(minutes=i)) for i in range(1000)]
    audit.extend([{**r,"check":"independent_catalog"} for r in audit[:10]])
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent.parent) as tmp:
        root=Path(tmp)
        for symbol in CORE+EXTRA:
            data=base.copy()
            data["symbol"]=symbol
            data.loc[0,"AUC_sum"]=data.loc[0,"raw_auc_sum"]=.7 if symbol in CORE else .01
            path=root/f"{symbol}.parquet"
            data.to_parquet(path,index=False)
            paths.append(path)
            receipts.append(dict(symbol=symbol,year=2021,version="v1",
                                 sha256=dict(folds=["1"*64],audit=["2"*64])))
        expected={s:[2021] for s in CORE+EXTRA}
        result=run_from_verified(paths,pd.DataFrame(audit),receipts,expected,root)
        core,wide=result["cycles"]
        assert core["cycle_keep_features"] == core["observed_keep_combinations"] == 1
        assert wide["cycle_keep_features"] == 0 and wide["delta_from_core"] == -1
        assert wide["no_progress"] is None and not result["early_stop_evaluated"]
        expected[EXTRA[-1]].append(2022)
        result=run_from_verified(paths,pd.DataFrame(audit),receipts,expected,root)
        assert result["cycles"][1]["metric_status"] == "PARTIAL_SOURCE_COVERAGE"
        assert result["cycles"][1]["cycle_keep_features"] is None
    print("PASS: fixed native gates across 18 and 26 synthetic coins (KEEP 1 to 0), joint-ID normalization, partial-cycle suppression, day SE missing and no early-stop inference.")


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest",action="store_true",required=True)
    parser.parse_args()
    _selftest()
