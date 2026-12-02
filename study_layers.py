"""Adapters for signed DATA assets and point-in-time cross-sectional inputs.

Asset discovery is restricted to URLs and digests supplied by a READY marker.
No release listing or mutable branch is used to infer availability.
"""
import calendar
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import date
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
from urllib.parse import unquote, urlsplit

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests

from sealed_data import SEAL, guard, COUNTS
LAYER_GAPS=[]


_NAME=re.compile(
    r"(?P<symbol>[0-9A-Za-z]+)_(?P<layer>L[1234])_"
    r"(?P<lo>\d{4}-\d{2}-\d{2})_(?P<hi>\d{4}-\d{2}-\d{2})_"
    r"(?P<run>\d+)_(?P<attempt>\d+)_(?P<month>\d{6})_(?P<freq>data|1s|5s|15s|30s|1m)\.parquet"
)


def _list(obj):
    if obj is None:
        return []
    if isinstance(obj,str):
        return json.loads(obj) if obj.startswith("[") else [obj]
    return list(obj)


@dataclass(frozen=True)
class Asset:
    url: str
    digest: str
    first: pd.Timestamp
    end: pd.Timestamp
    frequency: str
    layer: str
    symbol: str = ""
    next_sibling: str = ""


class SourceOverlap(ValueError):
    """Two signed inputs could compete for the same observations."""


def _assets(markers,symbol,layer,year,freq):
    marker=markers.get(layer) or markers.get(f"{symbol}_{layer}") or {}
    if marker.get("status","").upper()!="OK":
        return []
    if marker.get("symbol")!=symbol or marker.get("layer")!=layer:
        raise ValueError(f"{symbol} {layer}: mismatched READY identity")
    urls=_list(marker.get("asset_urls"))
    hashes=marker.get("sha256s",marker.get("sha256"))
    if isinstance(hashes,dict):
        digests=[hashes.get(url,hashes.get(url.rsplit("/",1)[-1])) for url in urls]
    else:
        hashes=_list(hashes)
        if len(hashes)!=len(urls):
            raise ValueError(f"{symbol} {layer}: missing per-asset digests")
        digests=hashes
    out=[]
    seen_urls={}
    seen_content={}
    for url,digest in zip(urls,digests):
        split=urlsplit(url)
        prefix=f"/gordey1gog-a11y/rassvet-data/releases/download/data-v1-{symbol}/"
        if split.scheme!="https" or split.netloc!="github.com" or not split.path.startswith(prefix) or split.query or split.fragment:
            raise ValueError("Invalid DATA release URL in marker")
        name=unquote(split.path[len(prefix):])
        m=_NAME.fullmatch(name)
        if m is None or m["symbol"]!=symbol or m["layer"]!=layer:
            raise ValueError(f"Unverified DATA file period or layer: {name}")
        if m["freq"]!=freq or int(m["month"][:4])!=year:
            continue
        y,month=int(m["month"][:4]),int(m["month"][4:])
        lo=max(date(y,month,1),date.fromisoformat(m["lo"]))
        unit_lo,unit_hi=date.fromisoformat(m["lo"]),date.fromisoformat(m["hi"])
        guard(pd.Timestamp(unit_hi,tz="UTC")+pd.Timedelta(days=1)-pd.Timedelta(milliseconds=1))
        if (unit_lo>unit_hi or date(y,month,calendar.monthrange(y,month)[1])<unit_lo
                or date(y,month,1)>unit_hi):
            raise ValueError("Asset month lies outside marked period")
        # Two producer generations coexist: historical files rotate every
        # month; later L1/L2/L4 rotate only at the declared unit end. The
        # suffix identifies the first observed month, never the annual end.
        hi=(min(date(y,month,calendar.monthrange(y,month)[1]),unit_hi) if layer=="L3"
            else unit_hi)
        first=pd.Timestamp(lo,tz="UTC")
        end=pd.Timestamp(hi,tz="UTC")+pd.Timedelta(days=1)-pd.Timedelta(milliseconds=1)
        guard(end)
        if not isinstance(digest,str) or not re.fullmatch(r"[a-fA-F0-9]{64}",digest):
            raise ValueError(f"Invalid digest for {name}")
        digest=digest.lower()
        if url in seen_urls and seen_urls[url]!=digest:
            raise SourceOverlap("same READY URL has different SHA-256 pins")
        seen_urls[url]=digest
        identity=(symbol,layer,freq,unit_lo,unit_hi,first,hi)
        if digest in seen_content:
            if seen_content[digest]!=identity:
                raise SourceOverlap("identical signed bytes have conflicting declared periods")
            k="identical_asset_references_collapsed"
            COUNTS[k]=COUNTS.get(k,0)+1
            continue
        seen_content[digest]=identity
        out.append(Asset(url,digest,first,end,freq,layer,symbol))
    out.sort(key=lambda x:x.first)
    for i,(a,b) in enumerate(zip(out,out[1:])):
        if a.first==b.first:
            raise SourceOverlap(f"distinct signed sources have the same start: {a.digest} and {b.digest}")
        if a.end>=b.first:
            # A sibling bounds the earlier file; its actual footer must prove
            # disjointness. A missing sibling is never evidence of missing rows.
            out[i]=replace(a,end=b.first-pd.Timedelta(milliseconds=1),next_sibling=b.digest)
    return out


@contextmanager
def _opened(asset):
    if os.environ.get("GITHUB_ACTIONS")!="true":
        raise RuntimeError("Heavy DATA assets are read on GitHub Actions runners only")
    with tempfile.TemporaryDirectory(prefix="study-data-") as work:
        path=Path(work)/"input.parquet"
        for attempt in range(5):
            try:
                guard(asset.end)
                h=hashlib.sha256()
                size=0
                with requests.get(asset.url,stream=True,timeout=(15,120)) as response:
                    response.raise_for_status()
                    with path.open("wb") as file:
                        for chunk in response.iter_content(2**20):
                            size+=len(chunk)
                            if size>1_900_000_000:
                                raise ValueError("DATA asset exceeded size contract")
                            h.update(chunk)
                            file.write(chunk)
                if h.hexdigest()!=asset.digest:
                    raise ValueError("DATA asset SHA256 mismatch")
                break
            except (requests.RequestException, OSError, ValueError):
                if attempt==4:
                    raise
                time.sleep(2**attempt)
        guard(asset.end)
        with pq.ParquetFile(path) as file:
            yield file


def _batches(asset,lower=None,upper=None):
    with _opened(asset) as file:
        if "ts" not in file.schema.names:
            raise ValueError("DATA timestamp field ts missing")
        col=file.schema.names.index("ts")
        bounds=[]
        for group in range(file.num_row_groups):
            stats=file.metadata.row_group(group).column(col).statistics
            if not stats or not stats.has_min_max:
                raise ValueError("DATA rowgroup has no timestamp range")
            latest=guard(int(stats.max))
            earliest=guard(int(stats.min))
            if earliest<asset.first or earliest>latest or latest>asset.end+pd.Timedelta(milliseconds=1):
                if asset.next_sibling and latest>asset.end:
                    raise SourceOverlap(f"signed time ranges overlap: {asset.digest} and {asset.next_sibling}")
                raise ValueError("footer timestamp outside declared asset unit or mislabeled epoch")
            if bounds and earliest<=bounds[-1][1]:
                raise SourceOverlap("overlapping or unordered row-group ranges in "+asset.digest)
            bounds.append((earliest,latest))
        # Every footer is checked before the first data page, even when the
        # requested prefix excludes a later offending row group.
        for group,(earliest,latest) in enumerate(bounds):
            if (lower is not None and latest<lower) or (upper is not None and earliest>upper):
                continue
            guard(latest)
            block=file.read_row_group(group).to_pandas()
            if block.empty:
                continue
            raw_ts=block["ts"]
            if raw_ts.isna().any() or (raw_ts.gt(10**14).any() and not raw_ts.gt(10**14).all()):
                raise ValueError("null/mixed timestamp units in DATA row group")
            ts=pd.to_datetime(raw_ts,unit="us" if raw_ts.iloc[0]>10**14 else "ms",utc=True)
            guard(ts.max())
            if ts.min()!=earliest or ts.max()!=latest:
                raise ValueError("DATA rowgroup timestamp mismatch")
            block["ts"]=ts
            if asset.symbol and "symbol" in block:
                exact=block.symbol.eq(asset.symbol)
                excluded=int((~exact).sum())
                if excluded:
                    key="other_contract_rows_excluded"
                    COUNTS[key]=COUNTS.get(key,0)+excluded
                if not exact.any():
                    raise ValueError("no rows match the signed asset's exact symbol")
                block=block.loc[exact]
            if block.ts.duplicated().any():
                canonical=block.drop_duplicates()
                if canonical.ts.duplicated().any():
                    raise ValueError("conflicting payloads at the same timestamp for the same instrument")
                k="identical_source_rows_collapsed"
                COUNTS[k]=COUNTS.get(k,0)+len(block)-len(canonical)
                block=canonical
            ts=block.pop("ts")
            if not ts.is_monotonic_increasing:
                raise ValueError("non-monotone DATA timestamps for signed instrument")
            block.index=pd.DatetimeIndex(ts,name="timestamp")
            keep=(block.index>=asset.first)&(block.index<=asset.end)
            COUNTS["boundary_rows_dropped"]+=int((~keep).sum())
            if keep.any(): yield block.loc[keep]


def _column_subset(frame,mapping):
    return frame[[k for k in mapping if k in frame]].rename(columns=mapping)


def _normalize(block,layer):
    if layer=="L1":
        mapping={"sum_open_interest":"open_interest","sum_open_interest_value":"open_interest_value",
                 "count_long_short_ratio":"long_short_ratio",
                 "count_toptrader_long_short_ratio":"top_account_ratio",
                 "sum_toptrader_long_short_ratio":"top_position_ratio",
                 "sum_taker_long_short_vol_ratio":"taker_ratio"}
        dest=_column_subset(block,mapping)
    elif layer=="L2":
        dest=_column_subset(block,{"close":"premium_index","high":"premium_high","low":"premium_low"})
        dest.index+=pd.Timedelta(minutes=1)
    elif layer=="L3":
        mapping={"open":"open","high":"high","low":"low","close":"close","volume":"volume",
                 "quote_volume":"quote_volume","taker_buy_volume":"taker_buy_volume",
                 "taker_sell_volume":"taker_sell_volume","trade_count":"trades",
                 "aggregated_trade_count":"aggregated_trades","delta":"delta","vwap":"vwap",
                 "largest_single_trade_notional":"largest_single_trade_notional",
                 "large_trade_buy_notional":"large_trade_buy_notional",
                 "large_trade_sell_notional":"large_trade_sell_notional",
                 "warmup":"flow_warmup","cumulative_delta":"cumulative_delta"}
        dest=_column_subset(block,mapping)
    elif layer=="L4":
        dest=block.copy()
        if "imbalance_1" in dest:
            dest["book_imbalance"]=dest["imbalance_1"]
    else:
        raise ValueError(layer)
    if not len(dest.columns):
        raise ValueError(f"No recognized fields in {layer} payload")
    return dest


def _clipped(start,end):
    if start.tz is None or end.tz is None:
        raise ValueError("UTC timestamps required")
    # Right-boundary close can equal 00:00:00 after the final economic bar.
    guard(end-pd.Timedelta(milliseconds=1))
    return start,end


def enrich_minutes(marker_dict,symbol,year,minute_base):
    """Return enriched minute bars with a per-row availability flag per layer.

    L1 metrics and L4 depth snapshots appear at their observation time. L2
    premiums and L3 flow include the whole minute and become visible at close.
    """
    out=minute_base.copy()
    if out.empty:
        return out
    first,last=_clipped(out.index.min(),out.index.max())
    for layer,freq in (("L1","data"),("L2","data"),("L3","1m"),("L4","data")):
        parts=[]
        tolerance=pd.Timedelta(minutes=5 if layer=="L1" else 1)
        try:
            assets=_assets(marker_dict,symbol,layer,year,freq)
        except SourceOverlap as exc:
            LAYER_GAPS.append({"symbol":symbol,"year":year,"layer":layer,"reason":str(exc)[:240]})
            assets=[]
        for asset in assets:
            if asset.end+pd.Timedelta(milliseconds=1)<first-tolerance or asset.first>last:
                continue
            verified=[]
            try:
                for block in _batches(asset,first-tolerance,last):
                    data=_normalize(block,layer)
                    if layer=="L3":
                        data.index+=pd.Timedelta(minutes=1)
                        data=data.drop(columns=[c for c in data if c in out],errors="ignore")
                    verified.append(data)
            except SourceOverlap as exc:
                LAYER_GAPS.append({"symbol":symbol,"year":year,"layer":layer,
                                   "asset":asset.url,"sha256":asset.digest,"reason":str(exc)[:240]})
                parts.clear()
                break
            except (ValueError,OSError,requests.RequestException) as exc:
                # Invalid optional data never enters the feature grid. Preserve
                # the source digest and gap; minute-price events remain usable.
                LAYER_GAPS.append({"symbol":symbol,"year":year,"layer":layer,
                                   "asset":asset.url,"sha256":asset.digest,"reason":str(exc)[:240]})
                continue
            parts.extend(verified)
        flag=f"{layer.lower()}_missing"
        if not parts:
            out[flag]=np.uint8(1)
            continue
        native=pd.concat(parts).sort_index()
        if native.index.has_duplicates:
            duplicated=native[native.index.duplicated(keep=False)]
            conflicting=duplicated.groupby(level=0).nunique(dropna=False).max(axis=1).gt(1)
            native=native[~native.index.duplicated(keep="first")]
            native.loc[conflicting[conflicting].index]=np.nan
        if layer=="L1":
            # Half-open freshness: a missing next 5-minute print becomes
            # unavailable at its scheduled time.
            aligned=native.reindex(out.index,method="ffill",tolerance=tolerance-pd.Timedelta(milliseconds=1))
        else:
            aligned=native.reindex(out.index)
        for col in aligned:
            out[col]=aligned[col]
        out[flag]=aligned.isna().all(axis=1).astype("uint8")
    out["layer_missing"]=out[[f"l{i}_missing" for i in range(1,5)]].max(axis=1).astype("uint8")
    return out


def load_layers(marker_dict,symbol,year,minute_base):
    """Yield one continuous UTC day of 1s bars per verified native DATA day.

    The producer writes each verified day as one L3 parquet rowgroup and omits
    seconds with zero trades. Those slots get zero volume and the previous
    observed close, strictly inside that verified day. An unobserved opening
    streak stays absent unless the immediately preceding minute close exists.
    The caller may concatenate adjoining blocks for rolling-feature warmup.
    """
    if minute_base.empty:
        return
    first,last=_clipped(minute_base.index.min(),minute_base.index.max())
    window_start=first-pd.Timedelta(minutes=1)
    delta=pd.Timedelta(seconds=1)
    fixed=("open","high","low","close")
    for asset in _assets(marker_dict,symbol,"L3",year,"1s"):
        if asset.end<window_start or asset.first>last:
            continue
        for raw in _batches(asset,window_start,last):
            bars=_normalize(raw,"L3")
            day=bars.index[0].normalize()
            if bars.index[-1].normalize()!=day:
                raise ValueError("Unexpected multi-day L3 row group")
            if not set(fixed).issubset(bars):
                raise ValueError("Missing second OHLC")
            start=max(day,window_start)
            end=min(day+pd.Timedelta(days=1),last)
            if start>=end:
                continue
            slots=pd.date_range(start,end,freq="s",inclusive="left")
            sec=bars.reindex(slots)
            no_trade=sec.close.isna()
            if bars.close.isna().any():
                raise ValueError("Native DATA trade bar has no close")
            carry=sec.close.ffill()
            previous=bars.loc[bars.index<start,"close"].tail(1)
            if len(previous):
                carry=carry.fillna(previous.iloc[0])
            elif start in minute_base.index:
                carry=carry.fillna(minute_base.at[start,"close"])
            for c in fixed:
                sec[c]=sec[c].where(~no_trade,carry)
            for c in ("volume","quote_volume","taker_buy_volume","taker_sell_volume","trades",
                      "aggregated_trades","delta","large_trade_buy_notional","large_trade_sell_notional"):
                if c in sec:
                    sec.loc[no_trade,c]=0.
            if "flow_warmup" in sec:
                sec["flow_warmup"]=sec["flow_warmup"].ffill()
            sec["no_trade_second"]=no_trade.astype("uint8")
            sec=sec.loc[sec.close.notna()].copy()
            sec.index+=delta
            sec.index.name="timestamp"
            for c in ("open_interest","open_interest_value","long_short_ratio","top_account_ratio","top_position_ratio",
                      "taker_ratio","mark_price","index_price","premium_index","book_imbalance","funding_rate",
                      "funding_change","funding_missing","l1_missing","l2_missing","l4_missing"):
                if c in minute_base:
                    sec[c]=minute_base[c].reindex(sec.index,method="ffill",tolerance=pd.Timedelta(seconds=59))
            sec["l3_missing"]=np.uint8(0)
            sec["layer_missing"]=sec.reindex(columns=["l1_missing","l2_missing","l4_missing"]).fillna(1).max(axis=1).astype("uint8")
            if len(sec):
                yield sec


def peer_context(symbol,year,symbols,reader):
    """Cross-sectional relative strength and aligned BTC/ETH observations.

    Reader returns authenticated, seal-checked bars for a symbol and year, with
    UTC boundary-close index. Uses quote-volume sums to compare denominations.
    Each rank includes only training peers with a valid observation and full
    required lookback. Transfer symbols never alter any training rank.
    """
    if not symbols:
        return {}
    peers=list(dict.fromkeys(symbols))
    needed=list(dict.fromkeys(peers+[symbol,"BTCUSDT","ETHUSDT"]))
    data={}
    lower=pd.Timestamp(f"{year}-01-01",tz="UTC")
    for name in needed:
        series=[]
        for y in (year-1,year):
            guard(min(SEAL,pd.Timestamp(f"{y+1}-01-01",tz="UTC")-pd.Timedelta(milliseconds=1)))
            if pd.Timestamp(f"{y}-01-01",tz="UTC")>SEAL:
                raise ValueError("Peer year outside research period")
            frame=reader(name,y,["close","quote_volume"])
            if frame is None or frame.empty:
                continue
            _clipped(frame.index.min(),frame.index.max())
            if frame.index.tz is None or frame.index.has_duplicates:
                raise ValueError("Peer bars require unique UTC timestamps")
            if y!=year:
                frame=frame.loc[frame.index>=lower-pd.Timedelta(days=1)]
            series.append(frame[["close","quote_volume"]].astype("float64"))
        if series:
            data[name]=pd.concat(series).sort_index()
            if data[name].index.has_duplicates:
                raise ValueError(f"Overlapping year partitions for {name}")
    if symbol not in data:
        return {}
    focal=data[symbol]
    idx=focal.index
    if idx.empty:
        return {}
    # Regular grid permits statement of an exact time horizon despite gaps.
    grid=pd.date_range(idx.min(),idx.max(),freq="min")
    valid_peers=[name for name in peers if name in data]
    ctx={k:data[s]["close"] for k,s in (("btc","BTCUSDT"),("eth","ETHUSDT")) if s in data}
    if not valid_peers:
        return ctx
    universe=list(dict.fromkeys(valid_peers+[symbol]))
    prices=pd.DataFrame({s:data[s].close.reindex(grid) for s in universe},index=grid)
    volumes=pd.DataFrame({s:data[s].quote_volume.reindex(grid) for s in universe},index=grid)
    for h,steps in (("1h",60),("4h",240),("1d",1440)):
        returns=prices/prices.shift(steps)-1
        turnover=volumes.rolling(steps,min_periods=steps).sum()
        for label,metric in (("return",returns),("volume",turnover)):
            u=metric[valid_peers]
            count=u.notna().sum(axis=1)
            focus=metric[symbol]
            less=u.lt(focus,axis=0).sum(axis=1)
            equal=u.eq(focus,axis=0).sum(axis=1)
            if symbol in valid_peers:
                rank=(less+(equal+1)/2)/count.replace(0,np.nan)
            else:
                rank=(less+.5*equal)/count.replace(0,np.nan)
            ctx[f"rank_{label}_{h}"]=rank.where(focus.notna()&(count>=2)).reindex(idx)
        if h=="1h":
            u=returns[valid_peers]
            ctx["market_up_share"]=(u.gt(0).sum(axis=1)/u.notna().sum(axis=1).replace(0,np.nan)).reindex(idx)
    return ctx


if __name__=="__main__":
    # Offline integration fixture: rowgroup bounds, close-time alignment,
    # transfer isolation, verified zero-trade seconds, and all four adapters.
    from io import BytesIO
    import pyarrow as pa
    from unittest.mock import patch
    import sys
    names=("BTCUSDT","ETHUSDT","ALTUSDT")
    t=pd.Timestamp("2020-01-02",tz="UTC")
    idx=pd.date_range(t+pd.Timedelta(minutes=1),periods=1800,freq="min")
    frames={}
    for j,name in enumerate(names):
        x=100+np.arange(len(idx))*(j+1)*.01
        frames[name]=pd.DataFrame({"open":x,"high":x,"low":x,"close":x,"volume":1.,"quote_volume":10.+j},index=idx)
    def reader(name,year,columns):
        return frames[name].loc[frames[name].index.year==year,columns]
    c=peer_context(names[-1],2020,names[:2],reader)
    assert c["rank_return_1h"].dropna().gt(.999).all()
    assert c["rank_volume_1h"].dropna().gt(.999).all()
    assert len(c["btc"])==len(idx)
    symbol="BTCUSDT"
    def enc(stamps):
        return [s.value//10**6 for s in stamps]
    input_rows={
        ("L1","data"):pd.DataFrame({"ts":enc([t]),"sum_open_interest":[21.],"count_long_short_ratio":[1.25]}),
        ("L2","data"):pd.DataFrame({"ts":enc([t]),"close":[.0007]}),
        ("L4","data"):pd.DataFrame({"ts":enc([idx[0]]),"imbalance_1":[.17]}),
        ("L3","1m"):pd.DataFrame({"ts":enc([t]),"delta":[4.]}),
        ("L3","1s"):pd.DataFrame({"ts":enc([t+pd.Timedelta(seconds=k) for k in (0,2)]),
                                  "open":[100.,103.],"high":[101.,103.],"low":[100.,103.],
                                  "close":[101.,103.],"volume":[1.,2.],"quote_volume":[101.,206.]})
    }
    data={}
    markers={}
    for (layer,freq),frame in input_rows.items():
        file=BytesIO()
        pq.write_table(pa.Table.from_pandas(frame,preserve_index=False),file)
        name=f"{symbol}_{layer}_2020-01-02_2020-01-02_123_1_202001_{freq}.parquet"
        url=f"https://github.com/gordey1gog-a11y/rassvet-data/releases/download/data-v1-{symbol}/{name}"
        data[url]=file.getvalue()
        marker=markers.setdefault(layer,{"symbol":symbol,"layer":layer,"status":"OK","asset_urls":[],"sha256s":[]})
        marker["asset_urls"].append(url)
        marker["sha256s"].append(hashlib.sha256(data[url]).hexdigest())
    @contextmanager
    def opened(asset):
        assert hashlib.sha256(data[asset.url]).hexdigest()==asset.digest
        with pq.ParquetFile(BytesIO(data[asset.url])) as file:
            yield file
    with patch.object(sys.modules[__name__],"_opened",opened):
        enriched=enrich_minutes(markers,symbol,2020,frames[symbol].iloc[:6])
        assert enriched.open_interest.iloc[:4].eq(21.).all() and pd.isna(enriched.open_interest.iloc[4])
        assert enriched.premium_index.iloc[0]==.0007 and pd.isna(enriched.premium_index.iloc[1])
        assert enriched.book_imbalance.iloc[0]==.17 and enriched.delta.iloc[0]==4.
        seconds=next(load_layers(markers,symbol,2020,enriched))
        assert len(seconds)==360 and seconds.index[0]==t+pd.Timedelta(seconds=1)
        assert seconds.close.iloc[1]==101. and seconds.volume.iloc[1]==0. and seconds.close.iloc[2]==103.
        assert seconds.no_trade_second.sum()==358
    print("Synthetic READY: 4 layers, 5 hashed parquet assets; close boundaries, gaps and 3-symbol ranks passed")
    if "--feature-coverage" in sys.argv:
        from study_features import FRAMES, feature_metadata, feature_frame, closed_bars
        meta=feature_metadata("1m")
        print("Minute definitions:",len(meta))
        refs=sorted({row["definition_ref"] for row in meta.values() if row["definition_ref"].startswith("F-")})
        print("Catalogue references:",",".join(refs))
        count=sum(len(feature_metadata(tf)) for tf in FRAMES)
        print("Total definitions across all 16 clocks:",count)
        known=feature_frame(frames[symbol],"1m",context=c,sample_index=idx[::30])
        present=[key for key,series in known.items() if series.notna().any()]
        print("Numeric columns on synthetic OHLCV and peers:",len(present))
        print("Catalogue references with a numerical synthetic observation:",
              ",".join(sorted({meta[k]["definition_ref"] for k in present if meta[k]["definition_ref"].startswith("F-")})))
