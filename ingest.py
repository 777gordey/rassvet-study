import json
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path
from sealed_data import KINDS, COUNTS, available, year_data


def gh(*args):
    return subprocess.check_output(["gh",*args],text=True).strip()


def put(tag, paths):
    for path in paths:
        if path.stat().st_size>1_900_000_000:
            raise ValueError(f"asset too large {path.name}")
    for attempt in range(5):
        old={r["name"]:r for r in json.loads(gh("release","view",tag,"--json","assets"))["assets"]}
        for p in paths:
            if p.name in old:
                with p.open("rb") as stream:
                    digest="sha256:"+hashlib.file_digest(stream,"sha256").hexdigest()
                remote=old[p.name].get("digest")
                if remote and digest!=remote:
                    raise ValueError(f"immutable asset digest differs: {p.name}")
        missing=[str(p) for p in paths if p.name not in old]
        if not missing:
            return
        try:
            gh("release","upload",tag,*missing)
            return
        except subprocess.CalledProcessError:
            if attempt==4:
                raise
            time.sleep(2**attempt)


def main(symbol):
    assert symbol.isalnum() and symbol.endswith("USDT")
    tag="events-v1-"+symbol
    root=Path("scratch")
    root.mkdir(exist_ok=True)
    gh("release","download",os.environ.get("FUNDING_TAG","inputs-night"),"--pattern","funding_20251101_14.csv","--dir",str(root))
    inventory={}
    for kind in KINDS:
        inventory[kind]=(available(symbol,kind,"monthly"),available(symbol,kind,"daily") if kind!="fundingRate" else {})
    years=sorted({int(k[:4]) for group in inventory["klines"] for k in group})
    if not years:
        raise RuntimeError("no pre-seal listing found")
    manifest={}
    for year in years:
        out=root/f"minutes_{symbol}_{year}.parquet"
        n,gaps=year_data(symbol,year,root/"funding_20251101_14.csv",out,inventory)
        completeness=root/f"coverage_{symbol}_{year}.json"
        completeness.write_text(json.dumps(gaps,separators=(",",":")))
        if n:
            put(tag,[out,completeness])
            manifest[str(year)]={"rows":n,"asset":out.name}
            out.unlink()
        else:
            raise RuntimeError(f"no candles for listed year {year}")
    done=root/f"minutes_{symbol}_complete.json"
    done.write_text(json.dumps({"symbol":symbol,"years":manifest,**COUNTS}))
    put(tag,[done])


if __name__=="__main__":
    main(sys.argv[1])

