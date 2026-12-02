"""Historical USD-M inputs. Public key listings are metadata only."""
import calendar
import hashlib
import io
import json
import re
import time
import zipfile
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

SEAL = pd.Timestamp("2025-11-14T23:59:59.999Z")
STOP = date(2025, 11, 14)
HTTP = requests.Session()
COUNTS = {"guard_blocked": 0, "boundary_rows_dropped": 0}
BASE = "https://data.binance.vision/"
BKT = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
KINDS = ("klines", "markPriceKlines", "indexPriceKlines", "fundingRate")


def guard(end):
    if isinstance(end, (int, float, np.integer, np.floating)):
        end = pd.to_datetime(end, unit="us" if end > 1e14 else "ms", utc=True)
    else:
        end = pd.to_datetime(end, utc=True)
    if pd.isna(end) or end > SEAL:
        COUNTS["guard_blocked"] += 1
        raise ValueError(f"unsealed or unknown period: {end}")
    return end


def request(url, params=None, optional=False):
    for attempt in range(5):
        try:
            r = HTTP.get(url, params=params, timeout=(15, 75))
            if optional and r.status_code == 404:
                return None
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def available(symbol, kind, freq):
    prefix = f"data/futures/um/{freq}/{kind}/{symbol}/" + ("" if kind == "fundingRate" else "1m/")
    args = {"list-type":"2", "prefix":prefix}
    keys = {}
    while True:
        root = ET.fromstring(request(BKT, args))
        for el in root.findall(".//{*}Key"):
            key = el.text or ""
            match = re.search(r"(\d{4}-\d{2}(?:-\d{2})?)\.zip$",key)
            if match:
                period = match[1]
                end = pd.Period(period, freq="M" if len(period)==7 else "D").end_time.date()
                if end <= STOP:
                    keys[period] = key
        token = root.findtext("{*}NextContinuationToken")
        if not token:
            return keys
        args["continuation-token"] = token


def archive(key, kind):
    match = re.search(r"(\d{4}-\d{2}(?:-\d{2})?)\.zip$",key)
    if not match:
        raise ValueError("unrecognised archive name")
    period = match[1]
    end = pd.Period(period, freq="M" if len(period)==7 else "D").end_time.floor("ms")
    guard(end)
    digest = request(BASE+key+".CHECKSUM").decode().split()[0].lower()
    guard(end)
    body = request(BASE+key)
    if hashlib.sha256(body).hexdigest() != digest:
        raise IOError("checksum mismatch: "+key)
    guard(end)
    with zipfile.ZipFile(io.BytesIO(body)) as z:
        names = [name for name in z.namelist() if name.endswith(".csv")]
        if len(names) != 1:
            raise ValueError("ambiguous csv in "+key)
        with z.open(names[0]) as f:
            raw = pd.read_csv(f, header=None, low_memory=False)
    times = pd.to_numeric(raw.iloc[:,0], errors="coerce")
    raw = raw.loc[times.notna()].apply(pd.to_numeric,errors="coerce")
    times = raw.iloc[:,0].to_numpy(dtype="int64")
    times = np.where(times>10**14,times//1000,times)
    if len(times):
        guard(times.max())
    # Last input bar closes immediately before the boundary index t. Drop any
    # right boundary outside the decision-time seal before downstream reads.
    idx = pd.to_datetime(times + (0 if kind=="fundingRate" else 60000), unit="ms",utc=True)
    if kind == "klines":
        out = raw.iloc[:,[1,2,3,4,5,7,8,9,10]].copy()
        out.columns=["open","high","low","close","volume","quote_volume","trades","taker_buy_volume","taker_buy_quote"]
    elif kind == "fundingRate":
        out = raw.iloc[:,[-1]].copy()
        out.columns=["funding_rate"]
    else:
        out = raw.iloc[:,[4]].copy()
        out.columns=["mark_price" if kind=="markPriceKlines" else "index_price"]
    out.index=idx
    if kind != "fundingRate":
        # Keep last legal bar for execution/path; its close timestamp is
        # 23:59:59.999 and its right boundary is 00:00:00.
        out = out.loc[out.index <= SEAL + pd.Timedelta(milliseconds=1)]
    return out


def year_data(symbol, year, release_funding, dest, inventory):
    dest = Path(dest)
    data, gaps = {}, []
    for kind in KINDS:
        frames = []
        monthly, daily = inventory[kind]
        for m in range(1,13):
            start = date(year,m,1)
            if start>STOP:
                break
            mo = start.strftime("%Y-%m")
            if mo in monthly:
                periods = [(mo, monthly[mo])]
            elif kind == "fundingRate":
                periods = []
            else:
                periods = [(k,v) for k,v in sorted(daily.items()) if k.startswith(mo)]
            for period,key in periods:
                try:
                    frames.append(archive(key,kind))
                except Exception as exc:
                    gaps.append({"kind":kind,"period":period,"reason":str(exc)[:180]})
        if frames:
            f = pd.concat(frames).sort_index()
            data[kind] = f.loc[~f.index.duplicated(keep="last")]
    if "klines" not in data:
        return None,gaps
    frame=data["klines"].copy()
    for kind in ("markPriceKlines","indexPriceKlines"):
        if kind in data:
            frame=frame.join(data[kind],how="left")
    funding=data.get("fundingRate",pd.DataFrame(columns=["funding_rate"], index=pd.DatetimeIndex([],tz="UTC")))
    if year==2025:
        guard(SEAL)
        fr=pd.read_csv(release_funding)
        rows=fr.loc[(fr.symbol==symbol)&(fr.status=="OK")]
        if len(rows):
            guard(rows.fundingTime.max())
            extra=pd.DataFrame({"funding_rate":rows.fundingRate.to_numpy()},index=pd.to_datetime(rows.fundingTime,unit="ms",utc=True))
            funding=pd.concat([funding,extra]).sort_index()
    if len(funding):
        funding=funding[~funding.index.duplicated(keep="last")]
        frame["funding_rate"]=funding.funding_rate.reindex(frame.index,method="ffill",tolerance=pd.Timedelta("24h"))
        actual=funding.funding_rate.groupby(funding.index.ceil("min")).sum()
        frame["funding_settlement"]=actual.reindex(frame.index,fill_value=0)
        cadence=actual.index.to_series().diff()
        frame["funding_change"]=actual.diff().where(cadence.eq(cadence.shift())).reindex(frame.index,method="ffill",tolerance=pd.Timedelta("24h"))
    else:
        frame["funding_rate"]=np.nan
    frame["funding_missing"]=frame.funding_rate.isna().astype("uint8")
    frame["funding_rate"]=frame.funding_rate.fillna(0.)
    frame.index.name="timestamp"
    frame.to_parquet(dest,compression="zstd")
    first = frame.index.min().floor("D")
    last = frame.index.max().ceil("D")
    counts=frame.close.resample("1D",closed="right",label="left").count()
    for dt,n in counts.items():
        gaps.append({"kind":"klines","period":dt.date().isoformat(),"observed_minutes":int(n),"expected_full_day":1440})
    return len(frame),gaps

