"""Sealed history per coin. Stream raw archive, commit compact evidence, then discard verified runner copies."""
import argparse
import calendar
import hashlib
import json
import os
import time
import urllib.error
from datetime import date,timedelta
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from bars import build,verified_source,bounds,SEAL
from continuous import Tape,selftest
from forward import inputs,outcomes,training_sample
from quarter import evaluate
from runner_funding import run as fetch_funding

DAY=86400000
def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
def note(out,data):
    with (out/"history_log.jsonl").open("a",encoding="utf-8") as f:
        f.write(json.dumps(data)+"\n")
    print(json.dumps(data),flush=True)
def get_period(coin,period,cache,built):
    path,checksum=verified_source(coin,period,[],cache)
    build(coin,period,path,built,checksum,8<<20)
    p=built/f"{coin}_{period}.parquet"
    meta=pq.ParquetFile(p).metadata
    compact_hash=digest(p)
    if meta.num_rows<=0 or meta.metadata[b"sha256"].decode()!=checksum:
        raise ValueError("Unverified compact bars")
    receipt={"period":period,"raw_sha256":checksum,"seconds_sha256":compact_hash,"rows":meta.num_rows}
    # Runner-only raw cache. No source on the owner's PC is reachable.
    if path.parent.resolve()!=cache.resolve():
        raise ValueError("Unexpected raw cache")
    path.unlink()
    return p,receipt
def periods(coin,month,listing,cache,built):
    if month!="2025-11":
        try:
            return [get_period(coin,month,cache,built)]
        except urllib.error.HTTPError as ex:
            if ex.code not in (403,404) or listing[:7]!=month:
                raise
    start=max(pd.Timestamp(month+"-01"),pd.Timestamp(listing))
    end=min(start+pd.offsets.MonthEnd(0),pd.Timestamp("2025-11-14"))
    files=[]
    for d in pd.date_range(start,end,freq="D"):
        try:
            files.append(get_period(coin,str(d.date()),cache,built))
        except urllib.error.HTTPError as ex:
            if ex.code not in (403,404) or files or month=="2025-11":
                raise
    if not files:
        raise FileNotFoundError(coin+"/"+month)
    return files
def mark_boundary(sparse):
    # No monthly November research input is opened. November is constructed from eligible days only.
    if len(sparse)==0 or (np.diff(sparse.bucket.to_numpy())<=0).any():
        raise ValueError("Nonunique seconds")
    assert sparse.last_ts.max()<=SEAL
def snapshot_rows(coin,month,tape,rows,out):
    d=out/"turns"/coin/month
    for (tf,r),v in rows.items():
        dest=d/str(tf)
        dest.mkdir(parents=True,exist_ok=True)
        v["coin"]=coin
        v["tf_s"]=tf
        v["threshold"]=r
        v["right_censored"]=False
        v.to_parquet(dest/f"{r}.parquet",index=False,compression="zstd")
    return sum(map(len,rows.values()))
def save_pending(coin,tape,out,tag):
    a=[]
    for (tf,r),ev in tape.pending.items():
        row=ev[-1]
        a.append(dict(coin=coin,tf_s=tf,threshold=r,pivot_ts=int(row[0]),confirmation_ts=int(row[1]),
                      next_direction=int(row[2]),pivot_price=row[3],confirmation_price=row[4],threshold_price=row[5],
                      leg_bp=np.nan,leg_seconds=np.nan,max_pullback_bp=np.nan,right_censored=True))
    if a:
        d=out/"censored"
        d.mkdir(exist_ok=True)
        pd.DataFrame(a).to_parquet(d/f"{coin}_{tag}.parquet",index=False)
def month_bounds(month):
    start=pd.Timestamp(month+"-01",tz="UTC")
    return start.value//10**6,min((start+pd.offsets.MonthBegin()).value//10**6-1,SEAL)
def process(coin,listing,begin,end,out,scratch,seeds):
    out.mkdir(parents=True,exist_ok=True)
    cache=scratch/"raw"
    built=scratch/"seconds"
    fund=scratch/"funding"
    train=out/"train"
    train.mkdir(exist_ok=True)
    test=scratch/"test"
    test.mkdir(parents=True,exist_ok=True)
    tape=Tape()
    recent=None
    quarter=None
    this_quarter=[]
    prior={tf:[] for tf in (1,5,15,30)}
    def finish(q,current):
        if not current:
            return
        for tf in (30,15,5,1):
            tests=[test/f"{m}_{tf}.parquet" for m in current if (test/f"{m}_{tf}.parquet").exists()]
            if len(prior[tf])>=12 and tests:
                evaluate(coin,tf,q,prior[tf],tests,out,seeds)
            for m in current:
                p=train/f"{coin}_{m}_{tf}.parquet"
                if p.exists():
                    prior[tf].append(p)
            for p in tests:
                if p.parent.resolve()==test.resolve():
                    p.unlink()
    for period in pd.period_range(max(listing[:7],begin),end,freq="M"):
        month=str(period)
        q=str(period.asfreq("Q"))
        if quarter and q!=quarter:
            finish(quarter,this_quarter)
            this_quarter=[]
        quarter=q
        try:
            parts=periods(coin,month,listing,cache,built)
        except (urllib.error.HTTPError,FileNotFoundError) as ex:
            if isinstance(ex,urllib.error.HTTPError) and ex.code not in (403,404):
                raise
            note(out,dict(coin=coin,month=month,status="MISSING",reason=str(ex)))
            save_pending(coin,tape,out,month+"-gap")
            tape=Tape()
            recent=None
            prior={tf:[] for tf in (1,5,15,30)}
            this_quarter=[]
            continue
        sparse=pd.concat([pd.read_parquet(p) for p,_ in parts],ignore_index=True)
        mark_boundary(sparse)
        a,b=month_bounds(month)
        if tape.end is None:
            a=max(a,int(sparse.bucket.iloc[0])*1000)
        rows=tape.add(sparse,a//1000,b//1000)
        count=snapshot_rows(coin,month,tape,rows,out)
        del rows
        receipt=dict(coin=coin,month=month,status="TURNS",rows=len(sparse),turns=count,parts=[r for _,r in parts])
        note(out,receipt)
        context=sparse if recent is None else pd.concat([recent,sparse],ignore_index=True)
        recent=sparse[sparse.bucket>=b//1000-2*3600].copy()
        try:
            if month!="2025-11":
                fetch_funding(fund,coin,month)
            for tf in (30,15,5,1):
                f,x=inputs(context,tf)
                entry,exit,gross,carry=outcomes(context,f,fund,coin,month,tf)
                sample=training_sample(f,x,entry,exit,gross,carry,month,tf,coin)
                sample.to_parquet(train/f"{coin}_{month}_{tf}.parquet",index=False,compression="zstd")
                if len(prior[tf])>=12:
                    ok=(f.index.to_numpy()>=a)&(f.index.to_numpy()<=b)
                    sub=x.iloc[np.flatnonzero(ok)].copy()
                    sub["ts"]=f.index.to_numpy()[ok]
                    sub["observed"]=f.observed.to_numpy()[ok]
                    sub["gross"]=gross[ok]
                    sub["carry"]=carry[ok]
                    sub.to_parquet(test/f"{month}_{tf}.parquet",index=False,compression="zstd")
                del f,x,sample
            this_quarter.append(month)
            note(out,dict(coin=coin,month=month,status="TRAIN_PANEL",prior_complete_months=len(prior[1])))
        except (FileNotFoundError,urllib.error.HTTPError,ValueError) as ex:
            note(out,dict(coin=coin,month=month,status="FUNDING_OR_PANEL_UNAVAILABLE",reason=str(ex)))
        for p,r in parts:
            if p.parent.resolve()!=built.resolve() or digest(p)!=r["seconds_sha256"]:
                raise ValueError("Scratch compact receipt mismatch")
            p.unlink()
    finish(quarter,this_quarter)
    save_pending(coin,tape,out,end)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--coin",required=True)
    p.add_argument("--listing",required=True)
    p.add_argument("--begin",required=True)
    p.add_argument("--end",default="2025-11")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--scratch",type=Path,required=True)
    p.add_argument("--seeds",type=int,default=20)
    a=p.parse_args()
    if a.end>"2025-11":
        raise ValueError("Outside seal")
    selftest()
    process(a.coin,a.listing,a.begin,a.end,a.out,a.scratch,a.seeds)

