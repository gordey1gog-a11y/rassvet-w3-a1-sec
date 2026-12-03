"""Per-partition distributions, UTC hour counts, prior-30d anomalies and matched controls."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pilot import panel
from turns import frame_of

def signal_factors(f,tf):
    v=f.volume
    q=f.quote
    out=pd.DataFrame(index=f.index)
    win=60//tf
    out["volume_60s"]=v.rolling(win).sum()
    out["taker_delta_60s"]=(2*f.buy-v).rolling(win).sum()
    out["trade_count_60s"]=f.trades.rolling(win).sum()
    out["large_buy"]=f.maxbuy.rolling(win).max()
    out["large_sell"]=f.maxsell.rolling(win).max()
    out["return_60s_bp"]=f.close.pct_change(win,fill_method=None)*10000
    high=f.high.shift().rolling(win).max()
    low=f.low.shift().rolling(win).min()
    out["upper_sweep_bp"]=(f.high/high-1).clip(lower=0)*10000
    out["lower_sweep_bp"]=(1-f.low/low).clip(lower=0)*10000
    out["return_after_high_bp"]=(1-f.close/f.high)*10000
    out["return_after_low_bp"]=(f.close/f.low-1)*10000
    return out
def run(source,turnroot,out,prior=None):
    coin,period=source.stem.split("_")
    t=frame_of(source)
    month_start=pd.Timestamp(period[:7]+"-01",tz="UTC").value//10**6
    if prior is not None:
        p=frame_of(prior)
        # Exact adjacent calendar months only. Prior month can be shorter than 30 days.
        if (pd.Period(prior.stem.split("_")[1],"M")+1)!=pd.Period(period,"M"):
            raise ValueError("Noncontiguous seed for rolling features")
        t=pd.concat([p[p.bucket>=(month_start//1000-31*86400)],t],ignore_index=True)
    stats=[]
    hourly=[]
    summary=[]
    out.mkdir(parents=True,exist_ok=True)
    for tf in (30,15,5,1):
        f=panel(t,tf)
        inputs=signal_factors(f,tf)
        timestamps=f.index.to_numpy()
        eligible=np.flatnonzero((timestamps>=month_start)&f.observed)
        path=turnroot/f"coin={coin}"/f"month={period}"/f"tf={tf}"
        seed=int.from_bytes(hashlib.sha256(f"{coin}/{period}/{tf}/20261203".encode()).digest()[:8],"little")
        catalogs={}
        for file in sorted(path.glob("*.parquet")):
            ev=pq.ParquetFile(file).read().to_pandas()
            completed=ev[~ev.startup_turn & ~ev.right_censored]
            exposure=len(np.flatnonzero(timestamps>=month_start))*tf/86400
            row=dict(coin=coin,period=period,tf=tf,threshold=file.stem,confirmed=len(ev),complete_legs=len(completed),covered_days=exposure,turns_per_day=len(ev)/exposure)
            for name in ("leg_bp","leg_seconds","max_pullback_bp"):
                for q in (.1,.5,.9):
                    row[f"{name}_p{int(q*100)}"]=completed[name].quantile(q)
            stats.append(row)
            hr=(ev.confirmation_ts//3600000)%24
            hourly.extend(dict(coin=coin,period=period,tf=tf,threshold=file.stem,hour=int(h),n=int(n)) for h,n in hr.value_counts().items())
            pos=np.searchsorted(timestamps,ev.confirmation_ts)
            match=pos<len(timestamps)
            pos=pos[match]
            truth=timestamps[pos]==ev.confirmation_ts.to_numpy()[match]
            pos=pos[truth]
            pool=np.setdiff1d(eligible,np.unique(pos),assume_unique=True)
            rng=np.random.default_rng(seed)
            controls=rng.choice(pool,5*len(pos),replace=5*len(pos)>len(pool)) if len(pool) else np.array([],dtype="int64")
            catalogs[file.stem]=(pos,controls)
        # Mergeable sparse explainer: one bit per family for each pre-decision lag.
        # Each partition retains all confirmation IDs including rows without a 30-day baseline.
        masks={k:np.zeros((len(a),4),dtype="uint16") for k,(a,b) in catalogs.items()}
        valid={k:np.zeros_like(v) for k,v in masks.items()}
        n30=30*86400//tf
        for bit,col in enumerate(inputs):
            x=inputs[col]
            history=x.shift().rolling(n30,min_periods=n30)
            z=((x-history.mean())/history.std().replace(0,np.nan)).to_numpy()
            for th,(a,b) in catalogs.items():
                for j,lag in enumerate((1,3,10,30)):
                    def counts(ix):
                        where=ix-lag
                        values=np.full(len(ix),np.nan)
                        ok=where>=0
                        values[ok]=z[where[ok]]
                        return np.isfinite(values),np.abs(values)>=2
                    av,ab=counts(a)
                    bv,bb=counts(b)
                    masks[th][:,j]|=ab.astype("uint16")<<bit
                    valid[th][:,j]|=av.astype("uint16")<<bit
                    summary.append(dict(coin=coin,period=period,tf=tf,threshold=th,feature=col,lag=lag,turns=len(a),controls=len(b),valid_turns=int(av.sum()),abnormal_turns=int(ab.sum()),valid_controls=int(bv.sum()),abnormal_controls=int(bb.sum())))
        for th,(a,b) in catalogs.items():
            detail={"confirmation_ts":timestamps[a]}
            for j,lag in enumerate((1,3,10,30)):
                detail[f"known_{lag}"]=valid[th][:,j]
                detail[f"abnormal_{lag}"]=masks[th][:,j]
            key=f"{coin}_{period}_{tf}_{th}.parquet"
            for name,cols in (("explainer",detail),("controls",{"control_ts":timestamps[b]})):
                dest=out/name/key
                dest.parent.mkdir(parents=True,exist_ok=True)
                pd.DataFrame(cols).to_parquet(dest,index=False,compression="zstd")
        del f,inputs,catalogs,masks,valid
    for name,rows in (("turn_stats",stats),("turn_hours",hourly),("reversal_rates",summary)):
        dest=out/name
        dest.mkdir(parents=True,exist_ok=True)
        pd.DataFrame(rows).to_parquet(dest/(source.stem+".parquet"),index=False,compression="zstd")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--turns",required=True,type=Path)
    p.add_argument("--prior",type=Path)
    p.add_argument("source",type=Path)
    a=p.parse_args()
    run(a.source,a.turns,a.out,a.prior)

