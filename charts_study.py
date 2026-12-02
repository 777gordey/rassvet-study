"""Reproducible, labelled illustrations from sealed STUDY event matrices.

python charts_study.py --plan plan.json --registry results/FEATURE_REGISTRY.csv --out results/charts
The plan lists the training universe and completed manifest shards, e.g.
{"training_coins":["BTCUSDT",...],"shards":[{"symbol":"BTCUSDT","year":2024,
"version":"v1","role":"training"}]}. Optionally give an EVENTS_MANIFEST.csv path
via --events-manifest; otherwise load each declared release manifest by ID.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sealed_data import SEAL, guard


TF = {"1s":1,"5s":5,"15s":15,"30s":30,"1m":60,"3m":180,"5m":300,"15m":900,"30m":1800,"1h":3600,"2h":7200,
      "4h":14400,"12h":43200,"1d":86400,"1w":604800,"1M":2678400}


def _volatility(symbol, minutes):
    stop = SEAL.normalize()+pd.Timedelta(days=1)
    start = stop - pd.Timedelta(days=120)
    empty = dict(symbol=symbol, complete_days=0, expected_days=120, median_daily_range=np.nan)
    if minutes.empty:
        return empty
    if minutes.index.tz is None or minutes.index.has_duplicates:
        raise ValueError("invalid minute index")
    mins = minutes.loc[(minutes.index>start) & (minutes.index<=stop)]
    if mins.empty:
        return empty
    guard(mins.index.max()-pd.Timedelta(milliseconds=1))
    data = mins.dropna(subset=["high","low","close"]).sort_index()
    days = (data.index-pd.Timedelta(nanoseconds=1)).floor("D")
    groups = data.groupby(days)
    valid = groups.size().eq(1440)
    v = (groups.high.max()-groups.low.min())/groups.close.last()
    v = v[valid & np.isfinite(v)]
    return dict(symbol=symbol, complete_days=len(v), expected_days=120,
                median_daily_range=float(v.median()) if len(v) else np.nan)


def _strata(registry):
    # Diagnostics can illustrate measured candidates even if fewer than five
    # pass global BH. Verdict and evidence are disclosed next to each panel.
    r = registry[(registry.target=="reverse") & registry.timeframe.isin(TF)
                 & registry.oos_folds.gt(0) & registry.audit_mismatches.eq(0)
                 & registry.shift_retention.ge(.2)].copy()
    r["is_keep"] = r.verdict.eq("KEEP")
    if "version" not in r: r["version"]="v1"
    r = r.sort_values(["is_keep","years_same_sign","coins_same_sign","decile_net_bp","AUC","candidate_id"],
                      ascending=[False,False,False,False,False,True])
    groups = []
    seen = set()
    for row in r.itertuples(index=False):
        key = (row.version,row.timeframe,str(row.threshold))
        if key in seen:
            continue
        seen.add(key)
        sub = r[(r.version==key[0]) & (r.timeframe==key[1]) & (r.threshold.astype(str)==key[2])]
        first = sub.drop_duplicates("feature_id").head(5)
        groups.append((key,first))
    return sorted(groups,key=lambda g:-len(g[1]))


def _examples(e, symbol):
    if e.empty:
        return e
    d=e.loc[e.event_type.isin(["pullback_onset","pullback_bounce"]) & e.reverse.isin([0,1])].copy()
    if d.empty:
        return d
    guard(pd.to_datetime(d.resolution,utc=True).max())
    def key(row):
        text=f"20261202|{symbol}|{row.timestamp.isoformat()}"
        return hashlib.sha256(text.encode()).hexdigest()
    d["selection_hash"]=[key(row) for row in d.itertuples(index=False)]
    # A bounce and onset may share a resolved move. Use at most one illustration.
    d=d.sort_values(["selection_hash","event_type"],kind="stable").drop_duplicates(
        ["resolution","direction","reverse"])
    return pd.concat([d[d.reverse.eq(1)].head(3),d[d.reverse.eq(0)].head(2)]).sort_values("timestamp")


def _plot(row, series, minutes, ranks, symbol, tf, threshold, version, dest):
    decision=pd.Timestamp(row.timestamp)
    resolution=pd.Timestamp(row.resolution)
    span=pd.Timedelta(seconds=TF[tf])
    left=decision - max(24*span,pd.Timedelta(minutes=2))
    right=min(SEAL,resolution+max(8*span,pd.Timedelta(minutes=2)))
    px=minutes.loc[left:right,"close"].dropna().sort_index()
    if px.empty or not px.index.min()<=decision or not px.index.max()>=resolution:
        return "missing price coverage at decision or resolution"
    guard(px.index.max()-pd.Timedelta(milliseconds=1))
    data=series.loc[left:right]
    if data.empty:
        return "no feature observations in example window"
    if not any(data[c].notna().any() for c in ranks.feature_id):
        return "all ranked instruments unavailable in window"
    # Keep extremes when a long price trace is compressed into display buckets.
    step=max(1,int(np.ceil(len(px)/380)))
    envelope=px.groupby(np.arange(len(px))//step).agg(["min","max","last"])
    clocks=px.index.to_series().groupby(np.arange(len(px))//step).last()
    fig,axes=plt.subplots(len(ranks)+1,1,figsize=(11.5,2.1+1.04*len(ranks)),
                          sharex=True,gridspec_kw={"height_ratios":[2.3]+[1]*len(ranks)})
    axes=np.atleast_1d(axes)
    navy="#172a3a"; red="#b4483f"; blue="#216487"; green="#247151"
    verdict="REVERSE" if row.reverse==1 else "CONTINUE"
    fig.suptitle(f"{symbol}   {verdict}   {version} · {tf} bars, {threshold} swing",x=.105,
                 ha="left",fontweight="bold",color=navy,fontsize=15)
    ax=axes[0]
    ax.plot(clocks.to_numpy(),envelope["last"],color=navy,linewidth=1.3)
    ax.fill_between(clocks.to_numpy(),envelope["min"],envelope["max"],color=blue,alpha=.16)
    ax.set_ylabel("1m close")
    ax.set_title(f"UTC decision {decision:%Y-%m-%d %H:%M}   |   resolved {resolution:%Y-%m-%d %H:%M}"
                 f"   |   prior direction {'up' if row.direction>0 else 'down'}",
                 loc="left",fontsize=9,color="#41586b")
    for ax,rank in zip(axes[1:],ranks.itertuples(index=False)):
        values=data[rank.feature_id].dropna()
        if not values.empty:
            ax.scatter(values.index,values,s=6,color=blue,alpha=.72,rasterized=True)
            if decision in values.index:
                ax.scatter([decision],[values.loc[decision]],s=18,color=navy,zorder=3)
        else:
            ax.text(.01,.5,"No observation in this window",transform=ax.transAxes,
                    color="#666666",fontsize=8,va="center")
        ax.set_ylabel(rank.feature_id.replace("F_"+tf+"__","").replace("__"," "),
                      rotation=0,ha="right",va="center",fontsize=7)
        ax.text(.996,.92,f"{rank.verdict}  |  OOS AUC {rank.AUC:.3f}",ha="right",va="top",
                transform=ax.transAxes,color="#546673",fontsize=7,
                bbox={"facecolor":"white","edgecolor":"none","alpha":.8,"pad":1})
    for ax in axes:
        ax.axvspan(decision,resolution,color="#dce8f1",alpha=.32)
        ax.axvline(decision,color=green,lw=1,ls="--")
        ax.axvline(resolution,color=red,lw=1,ls=":")
        ax.grid(axis="y",color="#d5dde3",alpha=.55,lw=.6)
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(labelsize=7)
    locator=mdates.AutoDateLocator(minticks=3,maxticks=8)
    axes[-1].xaxis.set_major_locator(locator)
    axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    note=(" One-minute price cannot resolve intraminute price changes." if TF[tf]<60 else "")
    fig.text(.06,.012,"Green dashed = decision. Red dotted = resolution. Feature dots are saved observations."
             +note,fontsize=8,color="#41586b")
    fig.subplots_adjust(left=.205,right=.98,top=.88,bottom=.105,hspace=.22)
    fig.savefig(dest,dpi=130)
    plt.close(fig)
    return None


def make_charts(plan, registry, output, merged=None, minute_reader=None, manifest_reader=None,
                frame_reader=None):
    if minute_reader is None:
        from matrix import minute_reader
    if manifest_reader is None or frame_reader is None:
        from score_job import manifest, get_frame
        manifest_reader=manifest_reader or manifest
        frame_reader=frame_reader or get_frame
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    shards=plan["shards"]
    universe=sorted(set(plan.get("peers") or plan.get("training_coins") or [
        row["symbol"] for row in shards if row.get("role")=="training"]))
    if not universe:
        raise ValueError("explicit training universe is required")
    if any(not re.fullmatch(r"[A-Z0-9]+USDT",s) for s in universe):
        raise ValueError("invalid symbol in declared training universe")
    ranks=_strata(registry)
    vol=[]; gaps=[]; records=[]
    for symbol in universe:
        try:
            guard(SEAL)
            bars=minute_reader(symbol,SEAL.year,columns=["high","low","close"])
            vol.append(_volatility(symbol,bars))
        except Exception as exc:
            gaps.append({"symbol":symbol,"stage":"volatility","reason":str(exc)})
    v=pd.DataFrame(vol,columns=["symbol","complete_days","expected_days","median_daily_range"])
    v=v.sort_values(["median_daily_range","symbol"],ascending=[False,True],na_position="last")
    v.to_csv(output/"CHART_COIN_VOLATILITY.csv",index=False)
    picks=(["BTCUSDT"] if "BTCUSDT" in universe else [])+v.loc[
        v.symbol.ne("BTCUSDT") & v.median_daily_range.notna(),"symbol"].head(3).tolist()
    for symbol in picks:
        available={}
        for sh in shards:
            if sh["symbol"]!=symbol:
                continue
            year=int(sh["year"])
            version=sh.get("version","v1")
            if (version,year) in available:
                raise ValueError("duplicate chart coin-year-version")
            try:
                guard(min(SEAL,pd.Timestamp(f"{year}-12-31T23:59:59Z")))
                if merged is None:
                    m=manifest_reader(symbol,version,year,required=False)
                else:
                    m=merged[(merged.symbol==symbol)&(merged.year==year)&(merged.version==version)]
                if len(m): available[version,year]=m
            except Exception as exc:
                gaps.append({"symbol":symbol,"year":year,"stage":"manifest","reason":str(exc)})
        if not available or not ranks:
            gaps.append({"symbol":symbol,"stage":"examples",
                         "reason":"no dated event manifest or no ranked shift-surviving instrument"})
            continue
        examples=pd.DataFrame()
        event_cache={}
        for (version,tf,threshold), top in ranks:
            parts=[]
            for (edition,year),m in available.items():
                if edition!=version: continue
                if not ((m.timeframe==tf)&(m.kind=="events")).any(): continue
                try:
                    cols=["timestamp","resolution","event_type","threshold","direction","reverse"]
                    if (edition,tf,year) not in event_cache:
                        event_cache[edition,tf,year]=frame_reader(m,tf,"events",cols)
                    group=event_cache[edition,tf,year]
                    if len(group):
                        parts.append(group[group.threshold.astype(str)==threshold])
                except Exception as exc:
                    gaps.append({"symbol":symbol,"year":year,"stage":"events","reason":str(exc)})
            if parts:
                possible=_examples(pd.concat(parts,ignore_index=True),symbol)
                if len(possible)>len(examples):
                    examples=possible
                    chosen=(version,tf,threshold,top)
                if len(examples)==5: break
        if examples.empty:
            gaps.append({"symbol":symbol,"stage":"examples","reason":"zero resolved candidate events"})
            continue
        version,tf,threshold,top=chosen
        if len(top)<5:
            gaps.append({"symbol":symbol,"stage":"overlays","reason":f"only {len(top)}/5 ranked instruments"})
        series_cache={}; price_cache={}
        for row in examples.itertuples(index=False):
            try:
                margin=pd.Timedelta(seconds=TF[tf])
                left=pd.Timestamp(row.timestamp)-max(24*margin,pd.Timedelta(minutes=2))
                right=min(SEAL,pd.Timestamp(row.resolution)+max(8*margin,pd.Timedelta(minutes=2)))
                frames=[]; prices=[]
                for year in range(max(2019,left.year),right.year+1):
                    guard(min(SEAL,pd.Timestamp(f"{year}-12-31T23:59:59Z")))
                    if year not in price_cache:
                        price_cache[year]=minute_reader(symbol,year,columns=["close"])
                    if not price_cache[year].empty:
                        prices.append(price_cache[year].loc[left:right])
                    if (version,year) in available:
                        if year not in series_cache:
                            series_cache[year]=frame_reader(available[version,year],tf,"features",top.feature_id.tolist())
                        if not series_cache[year].empty:
                            frames.append(series_cache[year].loc[left:right])
                if not prices or not frames:
                    raise ValueError("missing price or feature partition")
                px=pd.concat(prices).sort_index(); f=pd.concat(frames).sort_index()
                f=f[~f.index.duplicated(keep="last")]
                name=f"{symbol}_{version}_{pd.Timestamp(row.timestamp):%Y%m%dT%H%M%SZ}_{'REVERSE' if row.reverse else 'CONTINUE'}.png"
                problem=_plot(row,f,px,top,symbol,tf,threshold,version,output/name)
                if problem: raise ValueError(problem)
                missing=[fid for fid in top.feature_id if not f[fid].notna().any()]
                if missing:
                    gaps.append({"symbol":symbol,"timestamp":str(row.timestamp),"stage":"overlays",
                                 "reason":"No observed values for "+", ".join(missing)})
                records.append(dict(symbol=symbol,filename=name,timestamp=str(row.timestamp),
                    resolution=str(row.resolution),outcome="REVERSE" if row.reverse else "CONTINUE",
                    version=version,timeframe=tf,threshold=threshold,selection_hash=row.selection_hash,
                    feature_ids="|".join(top.feature_id),verdicts="|".join(top.verdict),
                    missing_ids="|".join(missing)))
            except Exception as exc:
                gaps.append({"symbol":symbol,"timestamp":str(row.timestamp),"stage":"plot","reason":str(exc)})
    pd.DataFrame(records,columns=["symbol","filename","timestamp","resolution","outcome","timeframe",
                 "version","threshold","selection_hash","feature_ids","verdicts","missing_ids"]).to_csv(output/"CHART_INDEX.csv",index=False)
    result={"written":len(records),"requested":20,"symbols":picks,"training_universe":len(universe),
            "volatility_complete_universe":int(v.complete_days.eq(120).sum()),
            "gaps":gaps,"examples":"seeded stratified examples, independent of feature values and P&L"}
    (output/"CHARTS.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result


def run_from_plan(job, root, merged=None):
    """Run on a GHA worker using the declared training universe and its scoped, private cache."""
    import matrix
    import score_job
    root=Path(root)
    output=root/"charts"
    output.mkdir(parents=True,exist_ok=True)
    guard(SEAL)
    reg=pd.read_csv(root/"FEATURE_REGISTRY.csv")
    orig=(matrix.CACHE,score_job.CACHE)
    with tempfile.TemporaryDirectory(dir=output) as temp:
        score_job.CACHE=matrix.CACHE=Path(temp)
        def projected(m,tf,kind,columns):
            try:
                return score_job.get_frame(m,tf,kind,columns)
            finally:
                for member in m.loc[(m.timeframe==tf)&(m.kind==kind),"member"]:
                    if Path(member).name!=member:
                        raise ValueError("invalid temporary member name")
                    (Path(temp)/"members"/member).unlink(missing_ok=True)
        try:
            return make_charts(job,reg,output,merged,minute_reader=matrix.minute_reader,
                               manifest_reader=score_job.manifest,frame_reader=projected)
        finally:
            matrix.CACHE,score_job.CACHE=orig


def _selftest():
    symbols=["BTCUSDT","AAAUSDT","BBBUSDT","CCCUSDT"]
    universe={"training_coins":symbols,"shards":[dict(symbol=s,year=2025,version="v1") for s in symbols]}
    idx=pd.date_range("2025-07-18 00:01",periods=120*1440,freq="min",tz="UTC")
    rng=np.random.default_rng(20261202)
    c=100*np.exp(np.cumsum(rng.normal(0,.0001,len(idx))))
    base=pd.DataFrame({"high":c*1.001,"low":c*.999,"close":c},index=idx)
    def minutes(symbol,year,columns):
        return base[columns] if year==2025 else pd.DataFrame()
    def manifests(symbol,version,year,required=False):
        return pd.DataFrame({"timeframe":["5m","5m"],"kind":["events","features"]})
    fids=[f"F_5m__SYNTH__{i}" for i in range(5)]
    mask=idx.minute%5==0
    data=pd.DataFrame({fid:c[mask]*(j+1) for j,fid in enumerate(fids)},index=idx[mask])
    times=idx[5000:140000:960]
    ev=pd.DataFrame(dict(timestamp=times,resolution=times+pd.Timedelta(minutes=40),
        event_type="pullback_onset",threshold="0.3pct",direction=1,reverse=np.arange(len(times))%2))
    def frames(m,tf,kind,columns):
        return (ev if kind=="events" else data)[columns]
    reg=pd.DataFrame(dict(feature_id=fids,candidate_id=fids,target="reverse",timeframe="5m",
        threshold="0.3pct",oos_folds=8,audit_mismatches=0,shift_retention=.8,verdict="KEEP",
        years_same_sign=4,coins_same_sign=3,decile_net_bp=2.,AUC=.55))
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent.parent) as tmp:
        result=make_charts(universe,reg,tmp,minute_reader=minutes,manifest_reader=manifests,frame_reader=frames)
        assert result["written"]==20 and len(list(Path(tmp).glob("*.png")))==20,result
        assert result["volatility_complete_universe"]==4,result
        print(json.dumps({"synthetic":True,"charts":result["written"],"full_120_day_windows":4}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan",type=Path); p.add_argument("--registry",type=Path)
    p.add_argument("--out",type=Path); p.add_argument("--events-manifest",type=Path)
    p.add_argument("--selftest",action="store_true")
    args=p.parse_args()
    if args.selftest:
        _selftest()
    else:
        if not (args.plan and args.registry and args.out):
            p.error("--plan, --registry and --out are required")
        guard(SEAL)
        reg=pd.read_csv(args.registry)
        merged=pd.read_csv(args.events_manifest) if args.events_manifest else None
        args.out.mkdir(parents=True,exist_ok=True)
        import matrix
        import score_job
        with tempfile.TemporaryDirectory(dir=args.out) as temp:
            # Use a private cache on this runner. The reader verifies the whole
            # member digest, projects only requested columns and can then drop
            # its temporary member, bounding disk across successive coins.
            score_job.CACHE=matrix.CACHE=Path(temp)
            def projected(m,tf,kind,columns):
                try:
                    return score_job.get_frame(m,tf,kind,columns)
                finally:
                    for member in m.loc[(m.timeframe==tf)&(m.kind==kind),"member"]:
                        if Path(member).name!=member:
                            raise ValueError("invalid temporary member name")
                        (Path(temp)/"members"/member).unlink(missing_ok=True)
            summary=make_charts(json.loads(args.plan.read_text(encoding="utf-8-sig")),reg,args.out,merged,
                    minute_reader=matrix.minute_reader,manifest_reader=score_job.manifest,frame_reader=projected)
        print(json.dumps({k:v for k,v in summary.items() if k!="gaps"}))
