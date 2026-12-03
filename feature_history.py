"""Prepare contiguous seconds turns and compact training data. Discovery runs on the PC."""
import argparse
import pickle
import urllib.error
from pathlib import Path
import pandas as pd
from continuous import Tape,selftest
from history import periods,mark_boundary,snapshot_rows,save_pending,month_bounds,digest,note
from forward import inputs,outcomes,training_sample
from runner_funding import run as fetch_funding

def process(a):
    selftest()
    w=a.scratch
    w.mkdir(parents=True,exist_ok=True)
    state=w/"state.pickle"
    if state.exists():
        with state.open("rb") as f:
            tape,recent,previous,stored_symbol=pickle.load(f)
        if stored_symbol!=a.coin:
            raise ValueError("Wrong saved symbol")
    else:
        tape,recent,previous=Tape(),None,None
    out=a.out/str(a.year)
    out.mkdir(parents=True,exist_ok=True)
    train=out/"train"
    train.mkdir(exist_ok=True)
    start=max(a.listing[:7],f"{a.year}-01")
    end=min("2025-11",f"{a.year}-12")
    for per in pd.period_range(start,end,freq="M"):
        month=str(per)
        if previous is not None and per!=pd.Period(previous,"M")+1:
            raise ValueError("Unannounced chronological gap")
        previous=month
        try:
            parts=periods(a.coin,month,a.listing,w/"raw",w/"bars")
        except (urllib.error.HTTPError,FileNotFoundError) as ex:
            if isinstance(ex,urllib.error.HTTPError) and ex.code not in (403,404):
                raise
            note(out,dict(coin=a.coin,month=month,status="MISSING",reason=str(ex)))
            save_pending(a.coin,tape,out,month+"-gap")
            tape,recent=Tape(),None
            continue
        tape_rows=pd.concat([pd.read_parquet(p) for p,_ in parts],ignore_index=True)
        mark_boundary(tape_rows)
        start_ms,end_ms=month_bounds(month)
        if tape.end is None:
            start_ms=max(start_ms,int(tape_rows.bucket.iloc[0])*1000)
        legs=tape.add(tape_rows,start_ms//1000,end_ms//1000)
        n=snapshot_rows(a.coin,month,tape,legs,out)
        del legs
        note(out,dict(coin=a.coin,month=month,status="TURNS",turns=n,occupied_seconds=len(tape_rows),parts=[r for _,r in parts]))
        context=tape_rows if recent is None else pd.concat([recent,tape_rows],ignore_index=True)
        recent=tape_rows[tape_rows.bucket>=end_ms//1000-2*3600].copy()
        try:
            if month!="2025-11":
                fetch_funding(w/"funding",a.coin,month)
            for tf in (30,15,5,1):
                bars,x=inputs(context,tf)
                entry,exit,gross,carry=outcomes(context,bars,w/"funding",a.coin,month,tf)
                sample=training_sample(bars,x,entry,exit,gross,carry,month,tf,a.coin)
                dest=train/f"{a.coin}_{month}_{tf}.parquet"
                sample.to_parquet(dest,index=False,compression="zstd")
                del x,bars,sample
            note(out,dict(coin=a.coin,month=month,status="FEATURE_PANEL",timeframes=4))
        except (urllib.error.HTTPError,FileNotFoundError,ValueError) as ex:
            note(out,dict(coin=a.coin,month=month,status="FUNDING_OR_PANEL_UNAVAILABLE",reason=str(ex)))
        for p,r in parts:
            if p.parent.resolve()!=(w/"bars").resolve() or digest(p)!=r["seconds_sha256"]:
                raise ValueError("Runner scratch checksum mismatch")
            p.unlink()
    if a.year==2025:
        save_pending(a.coin,tape,out,"seal")
    with state.open("wb") as f:
        pickle.dump((tape,recent,previous,a.coin),f,protocol=5)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--coin",required=True)
    p.add_argument("--listing",required=True)
    p.add_argument("--year",type=int,required=True)
    p.add_argument("--scratch",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    process(p.parse_args())

