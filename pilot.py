"""Preregistered H6 and range-reclaim diagnostics. In-month results are descriptive."""
import argparse
import calendar
import hashlib
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from turns import SEAL, frame_of

def fill(sparse,decision):
    # Inclusive decision .999; the next second's .999 print is eligible as well.
    ready=np.asarray(decision,dtype=np.int64)+1000
    assert (ready%1000==999).all()
    buckets=sparse.bucket.to_numpy()
    idx=np.searchsorted(buckets,ready//1000)
    safe=np.minimum(idx,len(buckets)-1)
    exactly=(idx<len(buckets)) & (buckets[safe]==ready//1000) & np.isfinite(sparse.at999.to_numpy()[safe])
    next_idx=np.searchsorted(buckets,ready//1000+1)
    j=np.minimum(next_idx,len(buckets)-1)
    price=np.where(exactly,sparse.at999.to_numpy()[safe],sparse.open.to_numpy()[j])
    stamp=np.where(exactly,ready,sparse.first_ts.to_numpy()[j])
    ok=exactly | (next_idx<len(buckets))
    assert np.all(stamp[ok]>=ready[ok])
    return np.where(ok,stamp,-1), np.where(ok,price,np.nan)
def panel(t,tf):
    agg={"open":"first","high":"max","low":"min","close":"last","volume":"sum","quote":"sum","buy":"sum","trades":"sum","maxbuy":"max","maxsell":"max"}
    f=t.groupby(t.bucket//tf,sort=False).agg(agg)
    # First/last partial bins are excluded unless subsequent input proves calendar coverage.
    idx=pd.RangeIndex(int(t.bucket.iloc[0]+tf-1)//tf,int((t.bucket.iloc[-1]+1)//tf))
    f=f.reindex(idx)
    f["observed"]=f.volume.notna()
    f["close"]=f.close.ffill()
    for c in ("open","high","low"):
        f[c]=f[c].fillna(f.close)
    for c in ("volume","quote","buy","trades","maxbuy","maxsell"):
        f[c]=f[c].fillna(0.)
    f.index=(f.index+1)*tf*1000-1
    return f
def funding(root,coin,month):
    if month=="2025-11":
        path=root/"night_20261202/study/funding_20251101_14.csv"
        if path.is_file():
            with path.open("rb") as f:
                if hashlib.file_digest(f,"sha256").hexdigest()!="08b8ef68f7a4cf1fe56501911702d99d430b53b9859c7fa297b69b569c8c8604":
                    raise ValueError("November funding receipt mismatch")
            t=pd.read_csv(path)
        else:
            import urllib.request
            import json
            url=f"https://fapi.binance.com/fapi/v1/fundingRate?symbol={coin}&startTime=1761955200000&endTime={SEAL}&limit=1000"
            with urllib.request.urlopen(url,timeout=30) as data:
                t=pd.DataFrame(json.load(data))
            if t.empty or len(t)>=1000 or not t.symbol.eq(coin).all():
                raise ValueError("Incomplete November funding response")
            t["status"]="OK"
        t=t[(t.symbol==coin)&(t.status=="OK")]
        times=t.fundingTime.to_numpy()
        rates=t.fundingRate.to_numpy(dtype=float)
        if len(times)<2 or np.any(np.diff(times)<=0) or not np.isfinite(rates).all() or times[0]<1761955200000 or np.max(np.diff(times))>8*3600000+60000:
            raise ValueError("Funding unavailable")
    else:
        if month>="2025-11":
            raise ValueError("Outside monthly funding seal")
        name=f"{coin}-fundingRate-{month}.zip"
        path=next((x for x in [root/"market_all/fundingRate"/coin/name,Path("C:/CRYPTO_market_all/fundingRate")/coin/name] if x.is_file()),None)
        if path is None:
            raise FileNotFoundError(name)
        t=pd.read_csv(path)
        t.columns=["ts","interval","rate"]
        times=t.ts.to_numpy()
        rates=t.rate.to_numpy()
        if len(times)<2 or not (np.diff(times)>0).all() or (np.diff(times)>t.interval.to_numpy()[1:]*3600000+60000).any():
            raise ValueError("Unverified funding intervals")
        # Require the full month to be bracketed to within one settlement cycle.
        start=pd.Timestamp(month+"-01",tz="UTC")
        end=start+pd.offsets.MonthBegin()
        if times[0]-start.value//10**6>t.interval.iloc[0]*3600000+60000 or end.value//10**6-times[-1]>t.interval.iloc[-1]*3600000+60000:
            raise ValueError("Funding edge gap")
    assert times.max()<=SEAL
    order=np.argsort(times)
    return times[order],np.r_[0,np.cumsum(rates[order])]
def after_settlements(ftime,prefix,entry,exit,side):
    return side*10000*(prefix[np.searchsorted(ftime,exit,"right")]-prefix[np.searchsorted(ftime,entry,"right")])
def first_after(mask):
    idx=np.arange(len(mask),dtype=np.int64)
    return np.minimum.accumulate(np.where(mask,idx,len(mask))[::-1])[::-1]
def run(source,out,root):
    coin,period=source.stem.split("_")
    t=frame_of(source)
    ft,fs=funding(root,coin,period[:7])
    monthly=[]
    for tf in (30,15,5,1):
        f=panel(t,tf)
        minute=60//tf
        q=f.quote.rolling(minute).sum()
        v=f.volume.rolling(minute).sum()
        imbalance=(2*f.buy.rolling(minute).sum()-v)/v.replace(0,np.nan)
        history=max(3600//tf,2)
        past=q.shift(minute).rolling(history,min_periods=history)
        burst=(q-past.mean())/past.std().replace(0,np.nan)
        edge_lo=f.low.shift().rolling(minute).min()
        edge_hi=f.high.shift().rolling(minute).max()
        signed=np.sign(imbalance.fillna(0)).to_numpy()
        rules=[
            ("H6_burst_flow_follow",((burst>=2)&f.observed).to_numpy(),signed),
            ("H6_burst_flow_fade",((burst>=2)&f.observed).to_numpy(),-signed),
            ("sweep_reclaim_lower",((f.low<edge_lo)&(f.close>edge_lo)&f.observed).to_numpy(),np.ones(len(f))),
            ("sweep_reclaim_upper",((f.high>edge_hi)&(f.close<edge_hi)&f.observed).to_numpy(),-np.ones(len(f)))]
        timestamps=f.index.to_numpy()
        fill_ts,fill_px=fill(t,timestamps)
        for name,mask,side_vec in rules:
            active=np.flatnonzero(mask & (side_vec!=0) & (fill_ts>=0))
            if not len(active):
                continue
            sides=side_vec[active]
            future=np.minimum(active+1,len(f)-1)
            opposite=first_after(signed<0)
            positive=first_after(signed>0)
            if name.startswith("sweep_reclaim_"):
                opp_rule_short=first_after(rules[3][1])
                opp_rule_long=first_after(rules[2][1])
            else:
                opp_rule_short=first_after(mask & (side_vec<0))
                opp_rule_long=first_after(mask & (side_vec>0))
            exits=[(f"E4_{bars}",active+bars) for bars in (1,4,16,64)]
            exits.extend([("E3_flow_reversal",np.where(sides>0,opposite[future],positive[future])),
                          ("E2_opposite",np.where(sides>0,opp_rule_short[future],opp_rule_long[future]))])
            for exit_id,ex in exits:
                jj=np.minimum(ex,len(f)-1)
                ok=(ex<len(f)) & (fill_ts[jj]>fill_ts[active])
                a=active[ok]
                b=jj[ok]
                if not len(a):
                    continue
                side=side_vec[a]
                gross=side*(fill_px[b]/fill_px[a]-1)*10000
                fee=np.full(len(a),16.)
                funding_bp=after_settlements(ft,fs,fill_ts[a],fill_ts[b],side)
                net=gross-fee-funding_bp
                row=pd.DataFrame(dict(day=fill_ts[a]//86400000,net=net,gross=gross,funding=funding_bp,
                    win=net>0,gross_gt16=gross>16,seconds=(fill_ts[b]-fill_ts[a])/1000,
                    w=np.where(net>0,net,0),loss=np.where(net<0,net,0),nloss=net<0))
                grouped=row.groupby("day").agg(n=("net","size"),net_sum=("net","sum"),gross_sum=("gross","sum"),
                    funding_sum=("funding","sum"),wins=("win","sum"),win_sum=("w","sum"),loss_sum=("loss","sum"),
                    losses=("nloss","sum"),gross_gt16=("gross_gt16","sum"),hold_sum=("seconds","sum"))
                grouped=grouped.reset_index().assign(coin=coin,tf=tf,rule=name,exit_id=exit_id,period=period)
                monthly.append(grouped)
        print(f"diagnostic {coin} {period} {tf}s",flush=True)
    if monthly:
        out.mkdir(parents=True,exist_ok=True)
        dst=out/f"{coin}_{period}.parquet"
        tmp=dst.with_suffix(".tmp")
        pd.concat(monthly,ignore_index=True).to_parquet(tmp,index=False,compression="zstd")
        tmp.replace(dst)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--root",type=Path,default=Path("D:/CRYPTO"))
    p.add_argument("sources",nargs="+",type=Path)
    a=p.parse_args()
    for s in a.sources:
        run(s,a.out,a.root)

