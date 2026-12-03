"""Causal seconds features and exact executable reference outcomes for quarterly discovery."""
import calendar
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from pilot import fill, panel, funding, after_settlements
from turns import SEAL
FEATURES=["volume_burst","taker_share","velocity","volatility","print_pressure","range_location","lower_reclaim","upper_reclaim","log_quote","absorption","buy_sweep","sell_sweep","clock_sin","clock_cos"]
def inputs(sparse,tf):
    f=panel(sparse,tf)
    n=60//tf
    q=f.quote.rolling(n).sum()
    vol=f.volume.rolling(n).sum()
    buy=f.buy.rolling(n).sum()
    prev=q.shift(n).rolling(3600//tf)
    hi=f.high.shift().rolling(5*n).max()
    lo=f.low.shift().rolling(5*n).min()
    speed=(f.close/f.close.shift(n)-1)*1e4
    sig=(f.close.pct_change(fill_method=None)*1e4).rolling(5*n).std()
    x=pd.DataFrame(index=f.index)
    x["volume_burst"]=(q-prev.mean())/prev.std().replace(0,np.nan)
    x["taker_share"]=2*buy/vol.replace(0,np.nan)-1
    x["velocity"]=speed
    x["volatility"]=sig
    mb=f.maxbuy.rolling(n).max()
    ms=f.maxsell.rolling(n).max()
    x["print_pressure"]=(mb-ms)/(mb+ms).replace(0,np.nan)
    x["range_location"]=(f.close-lo)/(hi-lo).replace(0,np.nan)
    x["lower_reclaim"]=((lo-f.low)/lo*1e4).clip(lower=0).where(f.close>lo,0)
    x["upper_reclaim"]=((f.high-hi)/hi*1e4).clip(lower=0).where(f.close<hi,0)
    x["log_quote"]=np.log1p(q)
    x["absorption"]=x.volume_burst.abs()/(1+speed.abs())
    x["buy_sweep"]=x.taker_share*x.lower_reclaim
    x["sell_sweep"]=x.taker_share*x.upper_reclaim
    angle=(f.index.to_numpy()%86400000)/86400000*2*np.pi
    x["clock_sin"],x["clock_cos"]=np.sin(angle),np.cos(angle)
    return f,x.replace([np.inf,-np.inf],np.nan).astype("float32")
def outcomes(sparse,f,root,coin,month,tf):
    ts=f.index.to_numpy()
    a,entry=fill(sparse,ts)
    # Reference outcome: first executable print after the decision exactly 60s later.
    b,exit_px=fill(sparse,ts+60000)
    times,prefix=funding(root,coin,month)
    start=pd.Timestamp(month+"-01",tz="UTC")
    end=min((start+pd.offsets.MonthBegin()).value//10**6,SEAL+1)
    ok=(a>=0)&(b>a)&(b<end)&(a>=start.value//10**6)&(ts>=start.value//10**6)
    gross=(exit_px/entry-1)*10000
    carry=after_settlements(times,prefix,a,b,1)
    gross[~ok]=np.nan
    carry[~ok]=np.nan
    return a,b,gross,carry
def training_sample(f,x,a,b,gross,carry,month,tf,coin):
    ts=f.index.to_numpy()
    # Identical UTC-second slots on each day permit literal day-shift targets.
    slot=((ts+1)//(tf*1000)-1)%(86400//tf)
    seed=int.from_bytes(hashlib.sha256(f"A1/{tf}/20261203".encode()).digest()[:8],"little")
    rng=np.random.default_rng(seed)
    chosen=rng.choice(86400//tf,size=min(512,86400//tf),replace=False)
    use=np.isin(slot,chosen)&np.isfinite(gross)
    sub=x.iloc[np.flatnonzero(use)].copy()
    sub["ts"]=ts[use]
    sub["resolved_ts"]=b[use]
    sub["slot"]=slot[use]
    sub["observed"]=f.observed.to_numpy()[use]
    sub["gross"]=gross[use]
    sub["carry"]=carry[use]
    sub["coin"]=coin
    sub["tf"]=tf
    sub["month"]=month
    return sub.reset_index(drop=True)
def add_train(sparse,root,coin,month,dest):
    dest.mkdir(parents=True,exist_ok=True)
    for tf in (30,15,5,1):
        output=dest/f"{coin}_{month}_{tf}.parquet"
        if output.exists():
            continue
        f,x=inputs(sparse,tf)
        a,b,g,c=outcomes(sparse,f,root,coin,month,tf)
        sub=training_sample(f,x,a,b,g,c,month,tf,coin)
        sub.to_parquet(output,index=False,compression="zstd")

