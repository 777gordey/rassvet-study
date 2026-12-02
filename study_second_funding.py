"""Exact, sparse funding pulses and funded native-seconds training labels."""
import hashlib
import re
import types

import numpy as np
import pandas as pd
import requests

import sealed_data
from sealed_data import SEAL, guard


HOLDOUT = {"BLESSUSDT","COAIUSDT","JCTUSDT","UAIUSDT"}
PREPARED_TAG = "inputs-night-final"
PREPARED_SHA = "08b8ef68f7a4cf1fe56501911702d99d430b53b9859c7fa297b69b569c8c8604"
NOV = pd.Timestamp("2025-11-01",tz="UTC")
DAY = pd.Timedelta(days=1)
SECOND = pd.Timedelta(seconds=1)
MS = pd.Timedelta(milliseconds=1)


def _empty():
    return pd.Series(dtype=float,index=pd.DatetimeIndex([],tz="UTC"),name="funding_rate")


def _normalize(raw, start, end):
    if raw.empty:
        return _empty()
    idx = raw.index
    if (not isinstance(idx,pd.DatetimeIndex) or idx.tz is None or idx.hasnans
            or idx.min()<start or idx.max()>end):
        raise ValueError("funding timestamps outside the declared source period")
    guard(idx.max())
    rate = pd.to_numeric(raw.funding_rate, errors="raise").astype(float)
    if not np.isfinite(rate).all():
        raise ValueError("nonfinite funding payment")
    if idx.has_duplicates:
        if rate.groupby(level=0).nunique().gt(1).any():
            raise ValueError("conflicting funding payments at the same timestamp")
        rate = rate[~rate.index.duplicated()]
    return rate.sort_index()


class SecondFunding:
    """Lazy monthly reads on a training runner. attach() consumes chronological L3 days."""
    def __init__(self, plan):
        self.symbol = str(plan["symbol"])
        if (plan.get("role")!="training" or self.symbol in HOLDOUT
                or not re.fullmatch(r"[A-Z0-9]+USDT",self.symbol)):
            raise ValueError("training-only funding ledger")
        self.months = {}
        self.sources = {}
        self.observed_days = set()
        self.index = None
        self.tag = plan.get("funding_tag",PREPARED_TAG)
        self.sha = plan.get("funding_sha256") or plan.get("funding_rest_sha256")
        if not self.sha:
            self.tag, self.sha = PREPARED_TAG, PREPARED_SHA
        if not re.fullmatch(r"[A-Za-z0-9_-]+",str(self.tag)) or not re.fullmatch(r"[a-f0-9]{64}",str(self.sha)):
            raise ValueError("unverified PREPARED funding reference")
        self.known_missing = set()
        self.last = self.first = None
        self.applied = self.flagged = self.seconds = 0

    def _rest(self):
        from matrix import CACHE, URL, fetch
        guard(SEAL)
        name="funding_20251101_14.csv"
        path=fetch(URL+self.tag+"/"+name,CACHE/self.tag/name,SEAL)
        guard(SEAL)
        with path.open("rb") as stream:
            if hashlib.file_digest(stream,"sha256").hexdigest()!=self.sha:
                raise ValueError("PREPARED funding content SHA-256 mismatch")
            stream.seek(0)
            csv=pd.read_csv(stream)
        rows=csv.loc[csv.symbol.eq(self.symbol)]
        if rows.empty or set(rows.status)=={"MISSING"}:
            return _empty().to_frame()
        if set(rows.status)!={"OK"}:
            raise ValueError("conflicting REST coverage status")
        t=pd.to_numeric(rows.fundingTime,errors="raise").to_numpy(float)
        if not np.isfinite(t).all() or not (t==np.floor(t)).all():
            raise ValueError("invalid PREPARED funding timestamp")
        return pd.DataFrame({"funding_rate":rows.fundingRate.to_numpy()},
                            index=pd.to_datetime(t.astype("int64"),unit="ms",utc=True))

    def _get_month(self, start):
        period=start.strftime("%Y-%m")
        if period in self.months:
            return self.months[period]
        end=min(start+pd.offsets.MonthBegin(1)-MS,SEAL)
        guard(end)
        if start>SEAL or (start>NOV):
            raise ValueError("unsealed funding interval")
        path=None
        status="OBSERVED"
        try:
            if start==NOV:
                path=self.tag+"/funding_20251101_14.csv"
                raw=self._rest()
            else:
                if self.index is None:
                    guard(end)
                    self.index=sealed_data.available(self.symbol,"fundingRate","monthly")
                path=self.index.get(period)
                expected=f"data/futures/um/monthly/fundingRate/{self.symbol}/{self.symbol}-fundingRate-{period}.zip"
                if path is not None and path!=expected:
                    raise ValueError("unexpected historical funding archive key")
                raw=sealed_data.archive(path,"fundingRate") if path else _empty().to_frame()
            rate=_normalize(raw,start,end)
            if rate.empty:
                status="MISSING"
        except requests.RequestException as exc:
            status="MISSING_NETWORK_"+type(exc).__name__
            rate=_empty()
        self.months[period]=rate
        self.observed_days.update(rate.index.normalize())
        self.sources[period]={"source":path,"status":status,"exact_payments":len(rate),
                              "prepared_sha256":self.sha if start==NOV else None}
        return rate

    def window(self, start, end):
        """Exact payments in closed endpoints and UTC days with no observed payment."""
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        if start.tz is None or end.tz is None or start>end:
            raise ValueError("invalid chronological funding bounds")
        start,end=start.tz_convert("UTC"),end.tz_convert("UTC")
        guard(end)
        lo=start.normalize().replace(day=1)
        frames=[self._get_month(m) for m in pd.date_range(lo,end,freq="MS")]
        rates=pd.concat(frames) if frames else _empty()
        days=pd.date_range(start.normalize(),end.normalize(),freq="D")
        missing=set(days).difference(self.observed_days)
        self.known_missing.update(missing)
        return rates.loc[start:end],missing

    def attach(self, day):
        if day.empty:
            return day
        ix=day.index
        if (not isinstance(ix,pd.DatetimeIndex) or ix.tz is None or ix.hasnans
                or not ix.is_monotonic_increasing or not ix.is_unique or not ix.equals(ix.floor("s"))):
            raise ValueError("expected unique ordered closed second bars")
        if self.last is not None and ix[0]<=self.last:
            raise ValueError("duplicate or intersecting funding application")
        guard(ix[-1]-MS)
        if ix[-1]>SEAL+MS:
            raise ValueError("unsealed bar")
        start=ix[0]-SECOND
        stop=min(ix[-1],SEAL)
        rates,missing=self.window(start,stop)
        # A payment on the opening boundary belongs to the preceding position.
        rates=rates[rates.index>start]
        slots=rates.index.ceil("s")
        selected=slots.isin(ix)
        rates,slots=rates[selected],slots[selected]
        groups=rates.groupby(slots)
        out=day.copy(deep=False)
        out["funding_settlement"]=groups.sum().reindex(ix,fill_value=0.).to_numpy()
        out["second_funding_count"]=groups.size().reindex(ix,fill_value=0).to_numpy(dtype="int32")
        out["second_funding_nonzero"]=rates.ne(0).groupby(slots).any().reindex(ix,fill_value=False).to_numpy(dtype="uint8")
        # (open,close] can intersect two UTC days at midnight; cover both.
        last_day=ix.where(ix<=SEAL,SEAL).normalize()
        flags=(ix-SECOND).normalize().isin(missing)|last_day.isin(missing)
        out["second_funding_missing"]=flags.astype("uint8")
        self.first=ix[0] if self.first is None else self.first
        self.last=ix[-1]
        self.applied+=len(rates); self.flagged+=int(flags.sum()); self.seconds+=len(ix)
        return out

    def receipt(self):
        return dict(symbol=self.symbol,sources=self.sources,source_periods=len(self.sources),
                    first_close_utc=str(self.first),last_close_utc=str(self.last),seconds=self.seconds,
                    pulses_applied=self.applied,seconds_with_missing_funding=self.flagged,
                    missing_utc_days=sorted(d.date().isoformat() for d in self.known_missing),
                    coverage_definition="UTC day with at least one signed settlement; no guarantee of intra-day archive completeness")


def barrier_labels_seconds(times,base,step=1):
    """Price/barrier logic from the frozen seconds path, carry on (entry open,exit].

    Stop/take inside a payment-bearing second has unknown ordering from OHLC.
    Mark that cell unavailable; discard any ambiguous primary label before
    label_events could encode a missing net value as a loss. Source gaps use
    the prescribed zero-payment fallback with explicit holding-window flags.
    """
    from study_events import barrier_labels as template
    from study_fast_paths import paths

    required={"funding_settlement","second_funding_missing","second_funding_count","second_funding_nonzero"}
    if step!=1 or not required.issubset(base):
        raise ValueError("seconds labels require signed execution tape and 1s base")
    if len(base):
        guard(base.index.max()-MS)
    pulses=base.funding_settlement.to_numpy(float)
    missing=base.second_funding_missing.to_numpy()
    count=base.second_funding_count.to_numpy()
    nonzero=base.second_funding_nonzero.to_numpy()
    if (not np.isfinite(pulses).all() or not np.isin(missing,[0,1]).all()
            or not np.isin(nonzero,[0,1]).all() or np.any(count<0)
            or np.any((count==0)&((nonzero!=0)|(pulses!=0)))
            or np.any((pulses!=0)&(nonzero==0))):
        raise ValueError("inconsistent signed seconds funding tape")
    cumulative=np.r_[0.,np.cumsum(pulses)]
    missing_count=np.r_[0,np.cumsum(missing,dtype=np.int64)]
    notes={}
    horizons=np.asarray([60,300,900,3600,14400])
    scales=np.array([.5,1.,1.5,2.,3.])

    def funded(pos,sigmas,op,hi,lo,cl,gap,unused,step):
        # A synthetic 1-bp increase per bar makes the existing kernel return
        # the exact native exit bar offset in its float32 carry slot. Maximum
        # offset 14,399 is exactly representable. Price outcomes stay unmodified.
        gross,offsets,mfe,mae=paths(pos,sigmas,op,hi,lo,cl,gap,np.arange(len(cl),dtype=float)/10000.,step)
        paid=np.full_like(offsets,np.nan)
        ambiguous_primary=np.zeros(len(pos),dtype=bool)
        primary_gap=np.zeros(len(pos),dtype=bool)
        horizon_gap=np.zeros(len(pos),dtype=bool)
        valid=np.flatnonzero(np.isfinite(offsets[:,0,0,0]))
        p=pos[valid]
        horizon_gap[valid]=missing_count[p+14400]>missing_count[p]
        for h,hs in enumerate(horizons):
            for m,scale in enumerate(scales):
                offset=offsets[valid,0,h,m]
                dist=np.rint(offset).astype(np.int64)
                if not np.array_equal(offset,dist) or np.any((dist<0)|(dist>=hs)):
                    raise ValueError("funding exit offset differs from native price path")
                j=p+dist
                upper=op[p]*(1+sigmas[valid]*scale); lower=op[p]*(1-sigmas[valid]*scale)
                at_open=(op[j]>=upper)|(op[j]<=lower)
                touched=(hi[j]>=upper)|(lo[j]<=lower)
                uncertain=touched & ~at_open & (nonzero[j]!=0)
                stop=j+(~at_open).astype(np.int64)
                bp=(cumulative[stop]-cumulative[p])*10000.
                bp[uncertain]=np.nan
                paid[valid,0,h,m]=bp
                paid[valid,1,h,m]=-bp
                if hs==3600 and scale==1.:
                    ambiguous_primary[valid]=uncertain
                    primary_gap[valid]=missing_count[stop]>missing_count[p]
        notes.update(ambiguous=ambiguous_primary,primary=primary_gap,h4=horizon_gap)
        return gross,paid,mfe,mae

    times=pd.DatetimeIndex(times).sort_values().unique()
    eligible=times[times+pd.Timedelta(hours=4)<=SEAL]
    env=dict(template.__globals__,paths=funded)
    native=types.FunctionType(template.__code__,env)
    out=native(eligible,base,1)
    loc=eligible.get_indexer(out.index)
    out["second_funding_primary_missing"]=notes["primary"][loc].astype("uint8")
    out["second_funding_4h_missing"]=notes["h4"][loc].astype("uint8")
    bad=notes["ambiguous"][loc]
    out=out.loc[~bad].copy()
    out.attrs["funding_ambiguous_primary_excluded"]=int(bad.sum())
    return out
