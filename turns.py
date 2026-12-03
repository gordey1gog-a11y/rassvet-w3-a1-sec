"""Close-to-close directional changes, with confirmation time and retrospective outgoing legs."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numba import njit

SEAL = 1763164799999
@njit(cache=True)
def directional(close,threshold):
    n=len(close)
    piv=np.empty(n,np.int64)
    conf=np.empty(n,np.int64)
    side=np.empty(n,np.int8)
    used=0
    hi=lo=-1
    trend=0
    for i in range(n):
        px=close[i]
        if not np.isfinite(px):
            continue
        if hi==-1 and not (threshold[i]>0):
            continue
        if hi==-1:
            hi=lo=i
        if trend>=0 and px>close[hi]:
            hi=i
        if trend<=0 and px<close[lo]:
            lo=i
        if trend>=0 and threshold[hi]>0 and (close[hi]-px)>=threshold[hi]:
            piv[used],conf[used],side[used]=hi,i,-1
            used+=1
            trend=-1
            lo=i
        elif trend<=0 and threshold[lo]>0 and (px-close[lo])>=threshold[lo]:
            piv[used],conf[used],side[used]=lo,i,1
            used+=1
            trend=1
            hi=i
    return piv[:used],conf[:used],side[:used]
@njit(cache=True)
def pulls(close,pivots,sides):
    x=np.full(len(pivots),np.nan)
    for k in range(len(pivots)-1):
        extreme=close[pivots[k]]
        worst=0.
        for j in range(pivots[k]+1,pivots[k+1]+1):
            px=close[j]
            if sides[k]==1:
                extreme=max(extreme,px)
                worst=max(worst,(extreme-px)/extreme)
            else:
                extreme=min(extreme,px)
                worst=max(worst,(px-extreme)/extreme)
        x[k]=worst*10000
    return x
def frame_of(source,columns=None):
    f=pd.read_parquet(source,columns=columns)
    if f.empty or (f.bucket.diff().dropna()<=0).any():
        raise ValueError(f"Bad seconds: {source}")
    assert int(f.bucket.max())*1000+999<=SEAL
    return f
def dense_prices(sparse,lo=None,hi=None):
    sparse=sparse.set_index("bucket")
    lo=int(sparse.index[0]) if lo is None else lo
    hi=int(sparse.index[-1]) if hi is None else hi
    frame=sparse.reindex(pd.RangeIndex(lo,hi+1,name="bucket"))
    frame["close"]=frame.close.ffill()
    for c in ("open","high","low"):
        frame[c]=frame[c].fillna(frame.close)
    return frame
def atr60(frame):
    prior=frame.close.shift(1)
    tr=np.maximum(frame.high,prior)-np.minimum(frame.low,prior)
    return tr.rolling(60,min_periods=60).mean()
def transform(full,tf):
    cols=["open","high","low","close","atr"]
    if tf==1:
        return full[cols]
    out=full[cols].groupby(full.index//tf,sort=False).agg({"open":"first","high":"max","low":"min","close":"last","atr":"last"})
    out.index=(out.index+1)*tf-1
    # Incomplete boundary bins lack a full observed calendar interval.
    return out[(out.index-tf+1>=full.index[0]) & (out.index<=full.index[-1])]
def label(frame,tf,coin,kind,amount,segment):
    close=frame.close.to_numpy()
    threshold=(close*(amount/10000)) if kind=="bp" else (frame.atr.to_numpy()*amount)
    piv,conf,side=directional(close,threshold)
    times=frame.index.to_numpy(dtype=np.int64)*1000+999
    leg=np.full(len(piv),np.nan)
    length=leg.copy()
    if len(leg)>1:
        leg[:-1]=np.abs(close[piv[1:]]/close[piv[:-1]]-1)*10000
        length[:-1]=(times[piv[1:]]-times[piv[:-1]])/1000
    return pd.DataFrame(dict(coin=coin,tf_s=np.int8(tf),threshold=f"{amount}{kind}",segment=segment,
        pivot_ts=times[piv],confirmation_ts=times[conf],next_direction=side,pivot_price=close[piv],confirmation_price=close[conf],
        threshold_price=threshold[piv],leg_bp=leg,leg_seconds=length,max_pullback_bp=pulls(close,piv,side),
        startup_turn=np.arange(len(piv))==0,right_censored=np.arange(len(piv))==len(piv)-1))
def process(source,out):
    coin,period=source.stem.split("_")
    full=dense_prices(frame_of(source,["bucket","open","high","low","close"]))
    full["atr"]=atr60(full)
    for tf in (30,15,5,1):
        bars=transform(full,tf)
        for kind,values in (("bp",(20,30,60,100)),("atr60s",(1,2,3,5))):
            for value in values:
                dest=out/f"coin={coin}"/f"month={period}"/f"tf={tf}"/f"{value}{kind}.parquet"
                if dest.exists():
                    continue
                turns=label(bars,tf,coin,kind,value,period)
                dest.parent.mkdir(parents=True,exist_ok=True)
                tmp=dest.with_suffix(".tmp")
                turns.to_parquet(tmp,index=False,compression="zstd")
                tmp.replace(dest)
        print(f"turns committed {coin} {period} {tf}s",flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("sources",nargs="+",type=Path)
    args=p.parse_args()
    for source in args.sources:
        process(source,args.out)

