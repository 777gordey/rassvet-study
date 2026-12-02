"""Lossless runner-side field projection of every row of the native FULL atlas."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import duckdb
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


KEY = ("version","candidate_id","role","symbol","year")
FIELDS = (*KEY,"feature_id","family","params","definition_ref","timeframe","threshold","target",
          "fold_rows","n_test","AUC","AUC_n","IC","IC_n","decile_net_bp","decile_net_bp_n",
          "raw_auc","raw_auc_n")
LIMIT = 1_900_000_000
SOURCE = "REVERSAL_ATLAS_FULL.parquet"
DEST = "REVERSAL_ATLAS_MEASURED.parquet"
RECEIPT = "REVERSAL_ATLAS_MEASURED_RECEIPT.json"


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def _literal(s):
    return "'" + str(s).replace("'","''") + "'"


def _identifiers(columns):
    return ",".join('"'+c+'"' for c in columns)


def _bits(array):
    # Preserve ±0 and NaN bit patterns, while comparing nulls independently
    # using Arrow's documented equality (null payload bytes are undefined).
    if pa.types.is_float64(array.type):
        return array.view(pa.uint64())
    if pa.types.is_float32(array.type):
        return array.view(pa.uint32())
    return array


def _unique(batch, previous):
    keys=[batch.column(batch.schema.get_field_index(k)) for k in KEY]
    if any(v.null_count for v in keys):
        raise ValueError("null in atlas identity")
    if previous==tuple(c[0].as_py() for c in keys):
        raise ValueError("duplicate candidate/role/symbol/year/version at batch boundary")
    if batch.num_rows>1:
        adjacent=None
        for col in keys:
            same=pc.equal(col.slice(1),col.slice(0,len(col)-1))
            adjacent=same if adjacent is None else pc.and_(adjacent,same)
        if pc.any(adjacent).as_py():
            raise ValueError("duplicate candidate/role/symbol/year/version")
    return tuple(c[-1].as_py() for c in keys)


def _next(reader):
    return next((batch for batch in reader if batch.num_rows),None)


def _compare(conn, query, path, source_schema, expected):
    projected=pq.ParquetFile(path)
    if projected.metadata.num_rows!=expected or projected.schema_arrow.names!=list(FIELDS):
        raise ValueError("projected population size or column identity differs")
    for r in range(projected.metadata.num_row_groups):
        group=projected.metadata.row_group(r)
        if any(group.column(i).compression!="ZSTD" for i in range(group.num_columns)):
            raise ValueError("projection requires lossless ZSTD on every column chunk")
    for field in FIELDS:
        if projected.schema_arrow.field(field).type!=source_schema.field(field).type:
            raise ValueError("projected physical value type differs: "+field)
    # Independent reference reads the original file. Projection is read in its
    # physical Parquet order, so corrupt ordering, loss, additions and edited
    # values all fail the same exact, bounded-memory merge comparison.
    ordered=conn.sql(query)
    source=iter(ordered.to_arrow_reader(batch_size=65536))
    dest=iter(projected.iter_batches(batch_size=65536,use_threads=False))
    a,b=_next(source),_next(dest)
    previous=None
    n=0
    while a is not None and b is not None:
        size=min(a.num_rows,b.num_rows)
        left,right=a.slice(0,size),b.slice(0,size)
        previous=_unique(left,previous)
        for i,col in enumerate(FIELDS):
            l,r=left.column(i),right.column(i)
            if l.type!=r.type or not _bits(l).equals(_bits(r)):
                raise ValueError(f"atlas value mismatch in {col}, sorted row block starting {n}")
        n+=size
        a=a.slice(size) if size<a.num_rows else _next(source)
        b=b.slice(size) if size<b.num_rows else _next(dest)
    if a is not None or b is not None or n!=expected:
        raise ValueError("atlas identity population differs")
    return n


def project_full(output_dir, expected_source_sha256=None):
    """Create and verify the projection in the native reduction directory; return receipt."""
    root=Path(output_dir)
    src=root/SOURCE
    dst=root/DEST
    receipt=root/RECEIPT
    initial=_sha(src)
    if expected_source_sha256 is not None and initial!=expected_source_sha256:
        raise ValueError("wide atlas SHA-256 differs from supplied source pin")
    footer=pq.ParquetFile(src)
    schema=footer.schema_arrow
    if any(schema.get_field_index(c)<0 for c in FIELDS):
        raise ValueError("required atlas value is missing or ambiguous")
    rows=footer.metadata.num_rows
    if receipt.exists():
        old=json.loads(receipt.read_text(encoding="utf-8"))
        if (old.get("source_sha256")!=initial or old.get("columns")!=list(FIELDS)
                or not dst.is_file() or old.get("sha256")!=_sha(dst)
                or old.get("verification")!="EXACT_ORDERED_VALUE_AND_KEY_COMPARISON"
                or old.get("rows_verified")!=rows or not dst.stat().st_size<LIMIT):
            raise ValueError("existing projection receipt conflicts with the original atlas")
    query=(f"select {_identifiers(FIELDS)} from read_parquet({_literal(src)}) "
           f"order by {_identifiers(KEY)}")
    with tempfile.TemporaryDirectory(dir=root) as work, duckdb.connect() as conn:
        work=Path(work)
        conn.execute("set threads=2")
        conn.execute("set memory_limit='2GB'")
        conn.execute("set preserve_insertion_order=true")
        conn.execute("set temp_directory="+_literal(work/"spill"))
        new=work/DEST
        # A previous interruption may leave an already renamed, unreceipted
        # projection. Verify that same file and issue a receipt on successful recovery.
        subject=dst if dst.exists() else new
        if not dst.exists():
            conn.execute(f"""copy ({query}) to {_literal(new)}
                          (format parquet, compression zstd, compression_level 12,
                           row_group_size 65536)""")
        length=subject.stat().st_size
        if length>=LIMIT:
            raise ValueError(f"projection exceeds release size limit: {length} bytes")
        verified=_compare(conn,query,subject,schema,rows)
        if _sha(src)!=initial:
            raise ValueError("wide atlas changed during verification")
        record=dict(source=SOURCE,source_sha256=initial,source_bytes=src.stat().st_size,
                    output=DEST,sha256=_sha(subject),bytes=length,encoding="ZSTD",
                    columns=list(FIELDS),unique_key=list(KEY),physical_order=list(KEY),
                    rows_verified=verified,source_rows=rows,limit_exclusive_bytes=LIMIT,
                    verification="EXACT_ORDERED_VALUE_AND_KEY_COMPARISON")
        pending=work/RECEIPT
        pending.write_text(json.dumps(record,indent=2),encoding="utf-8")
        if subject==new:
            new.replace(dst)
        pending.replace(receipt)
    return record


def _selftest():
    import numpy as np

    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent.parent) as temp:
        root=Path(temp)
        n=66000
        # Two row groups, unsorted keys, loss-sensitive floating values and
        # nullable metrics. Include a wide-only field to exercise projection.
        index=np.arange(n-1,-1,-1)
        metric=np.arange(n,dtype=float)/(n+7)
        metric[3:6]=[-0.0,np.nan,0.0]
        floats=pa.array(metric,mask=(index%131==0),from_pandas=False)
        fields={c:pa.array(["v"]*n) for c in FIELDS}
        fields["candidate_id"]=pa.array([f"candidate_{i//3:06}" for i in index])
        fields["year"]=pa.array(2020+index%3)
        for col in ("AUC","IC","raw_auc","decile_net_bp"):
            fields[col]=floats
        for col in ("AUC_n","IC_n","raw_auc_n","decile_net_bp_n","fold_rows","n_test"):
            fields[col]=pa.array(index%4)
        fields["shuffle_auc"]=floats
        pq.write_table(pa.table(fields),root/SOURCE,row_group_size=3173)
        digest=_sha(root/SOURCE)
        result=project_full(root,digest)
        assert result["rows_verified"]==n and result["source_sha256"]==digest
        assert project_full(root,digest)==result
        table=pq.read_table(root/DEST)
        i=table.schema.get_field_index("AUC")
        pq.write_table(table.set_column(i,"AUC",pa.nulls(n,type=pa.float64())),root/"altered.parquet",compression="zstd")
        query=(f"select {_identifiers(FIELDS)} from read_parquet({_literal(root/SOURCE)})"
               f" order by {_identifiers(KEY)}")
        with duckdb.connect() as conn:
            try:_compare(conn,query,root/"altered.parquet",pq.ParquetFile(root/SOURCE).schema_arrow,n)
            except ValueError as exc:assert "mismatch in AUC" in str(exc)
            else:raise AssertionError("altered measured return passed exact comparison")
        receipt_size=result["bytes"]
    print(f"PASS: {n} unsorted synthetic rows, nulls/NaN/signed zero, duplicate candidate across years, exact value tamper detection, idempotent retry; {receipt_size} bytes.")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    modes=cli.add_mutually_exclusive_group(required=True)
    modes.add_argument("--out",type=Path)
    modes.add_argument("--selftest",action="store_true")
    cli.add_argument("--source-sha256")
    args=cli.parse_args()
    if args.selftest:
        _selftest()
    else:
        print(json.dumps(project_full(args.out,args.source_sha256)))
