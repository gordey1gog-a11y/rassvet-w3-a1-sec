"""Sealed Binance aggregate prints to occupied seconds with exact entry boundary evidence."""
import argparse
import calendar
import hashlib
import os
import re
import urllib.request
import zipfile
from datetime import date
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as csv
import pyarrow.parquet as pq

SEAL = 1763164799999
NAMES = ["id","price","qty","first","last","ts","maker"]
TYPES = dict(zip(NAMES,[pa.int64(),pa.float64(),pa.float64(),pa.int64(),pa.int64(),pa.int64(),pa.bool_()]))
def bounds(period):
    if not re.fullmatch(r"20\d\d-\d\d(?:-\d\d)?",period):
        raise ValueError(period)
    start=date.fromisoformat(period+"-01" if len(period)==7 else period)
    if (len(period)==7 and period>="2025-11") or start>date(2025,11,14):
        raise ValueError("filename exceeds seal")
    lo=(start-date(1970,1,1)).days*86400000
    return lo,lo+(calendar.monthrange(start.year,start.month)[1] if len(period)==7 else 1)*86400000-1
def verified_source(symbol,period,raw,cache):
    bounds(period)
    name=f"{symbol}-aggTrades-{period}.zip"
    grain="monthly" if len(period)==7 else "daily"
    url=f"https://data.binance.vision/data/futures/um/{grain}/aggTrades/{symbol}/{name}"
    cache.mkdir(parents=True,exist_ok=True)
    file=next((x for x in [p/symbol/name for p in raw]+[cache/name] if x.is_file()),cache/name)
    if not file.exists():
        temp=file.with_suffix(".part")
        urllib.request.urlretrieve(url,temp)
        temp.replace(file)
    side=file.with_suffix(".zip.CHECKSUM")
    if side.is_file():
        checksum=side.read_text().split()[0]
    else:
        with urllib.request.urlopen(url+".CHECKSUM",timeout=60) as response:
            checksum=response.read(1024).decode().split()[0]
    with file.open("rb") as f:
        actual=hashlib.file_digest(f,"sha256").hexdigest()
    if actual.lower()!=checksum.lower():
        raise ValueError("published checksum mismatch "+name)
    return file,actual
def reduce_batch(df):
    g=df.groupby("bucket",sort=False,observed=True)
    return g.agg(open=("open","first"),high=("high","max"),low=("low","min"),close=("close","last"),
                 first_ts=("first_ts","first"),last_ts=("last_ts","last"),at999=("at999","first"),
                 volume=("volume","sum"),quote=("quote","sum"),buy=("buy","sum"),buyquote=("buyquote","sum"),
                 trades=("trades","sum"),prints=("prints","sum"),maxbuy=("maxbuy","max"),maxsell=("maxsell","max")).reset_index()
def build(symbol,period,path,out,checksum,block):
    lower,upper=bounds(period)
    chunks=[]
    with zipfile.ZipFile(path) as archive:
        members=[n for n in archive.namelist() if n.endswith(".csv")]
        if len(members)!=1:
            raise ValueError(members)
        with archive.open(members[0]) as src:
            header=int(not src.readline(1024).split(b",")[0].isdigit())
        with archive.open(members[0]) as src:
            stream=csv.open_csv(src,read_options=csv.ReadOptions(column_names=NAMES,skip_rows=header,block_size=block,use_threads=False),convert_options=csv.ConvertOptions(column_types=TYPES))
            prev_ts=prev_id=-1
            count=0
            for batch in stream:
                t=batch.to_pandas()
                ts=t.ts.to_numpy()
                assert int(ts.max())<=SEAL
                ids=t.id.to_numpy()
                if ts[0]<prev_ts or ids[0]<=prev_id or (np.diff(ts)<0).any() or (np.diff(ids)<=0).any() or ts[0]<lower or ts[-1]>upper:
                    raise ValueError("tick order or period mismatch")
                prev_ts,prev_id=ts[-1],ids[-1]
                bucket=ts//1000
                ix=np.r_[0,np.flatnonzero(np.diff(bucket))+1]
                ends=np.r_[ix[1:]-1,len(ts)-1]
                px=t.price.to_numpy()
                q=t.qty.to_numpy()
                buy=~t.maker.to_numpy()
                quote=q*px
                ix999=np.flatnonzero(ts%1000==999)
                boundary=np.full(len(ix),np.nan)
                if len(ix999):
                    keys,sub=np.unique(bucket[ix999],return_index=True)
                    boundary[np.searchsorted(bucket[ix],keys)]=px[ix999[sub]]
                sums=lambda x:np.add.reduceat(x,ix)
                part=pd.DataFrame(dict(bucket=bucket[ix],open=px[ix],high=np.maximum.reduceat(px,ix),low=np.minimum.reduceat(px,ix),close=px[ends],first_ts=ts[ix],last_ts=ts[ends],at999=boundary,volume=sums(q),quote=sums(quote),buy=sums(q*buy),buyquote=sums(quote*buy),trades=sums(t["last"].to_numpy()-t["first"].to_numpy()+1),prints=ends-ix+1,maxbuy=np.maximum.reduceat(np.where(buy,q,0),ix),maxsell=np.maximum.reduceat(np.where(buy,0,q),ix)))
                chunks.append(part)
                count+=len(t)
    if not chunks:
        raise ValueError("empty archive")
    frame=reduce_batch(pd.concat(chunks,ignore_index=True))
    assert int(frame.prints.sum())==count
    out.mkdir(parents=True,exist_ok=True)
    target=out/f"{symbol}_{period}.parquet"
    table=pa.Table.from_pandas(frame,preserve_index=False).replace_schema_metadata({b"symbol":symbol.encode(),b"period":period.encode(),b"sha256":checksum.encode(),b"raw_prints":str(count).encode()})
    tmp=target.with_suffix(".working")
    pq.write_table(table,tmp,compression="zstd",row_group_size=86400)
    assert pq.ParquetFile(tmp).metadata.num_rows==len(frame)
    tmp.replace(target)
    print(f"{symbol} {period}: {count} prints -> {len(frame)} occupied seconds",flush=True)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("pairs",nargs="+",help="SYMBOL:YYYY-MM or SYMBOL:YYYY-MM-DD")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--raw",type=Path,action="append",default=[])
    parser.add_argument("--cache",type=Path,required=True)
    parser.add_argument("--block",type=int,default=8<<20)
    a=parser.parse_args()
    for pair in a.pairs:
        symbol,period=pair.split(":")
        if not re.fullmatch(r"[A-Z0-9]+USDT",symbol):
            raise ValueError(symbol)
        if (a.out/f"{symbol}_{period}.parquet").exists():
            continue
        file,checksum=verified_source(symbol,period,a.raw,a.cache)
        build(symbol,period,file,a.out,checksum,a.block)
if __name__=="__main__":
    main()

