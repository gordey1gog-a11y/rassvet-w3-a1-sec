"""Evaluate the frozen public family definitions and retain per-family row masks."""
import hashlib
import importlib.util
import json
import urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
from pilot import panel
from turns import frame_of

SOURCE="https://raw.githubusercontent.com/777gordey/rassvet-study/9beb7b51089429019d4ddd9077d2d9e60305f571/study_features.py"
DIGEST="21d1ac9e06d626763995fcea0fd09cbeb8b7958934867bddd831fbfa2f5f1de0"
def module():
    path=Path("legacy_frozen/study_features.py")
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        urllib.request.urlretrieve(SOURCE,path)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=DIGEST:
        raise ValueError("Public catalogue source differs from the verified local copy")
    spec=importlib.util.spec_from_file_location("study_features",path)
    mod=importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    return mod
def run(source,out,hours):
    coin,period=source.stem.split("_")
    mod=module()
    raw=frame_of(source)
    raw=raw[raw.bucket<raw.bucket.iloc[0]+hours*3600]
    dest=out/"rollcall"
    dest.mkdir(parents=True,exist_ok=True)
    facts=[]
    variants=[]
    for tf in (30,15,5,1):
        bars=panel(raw,tf).rename(columns={"quote":"quote_volume","buy":"taker_buy_volume"})
        stamps=bars.index.to_numpy()
        bars.index=pd.to_datetime(stamps+1,unit="ms",utc=True)
        family_mask={}
        class Sink:
            def __init__(self,timeframe,index,sampled):
                self.timeframe,self.index,self.sampled=timeframe,index,sampled
                self.values,self.meta={},{}
            def add(self,family,params,value,ref=None,note=None):
                key=f"F_{self.timeframe}__{family}__{params}"
                if key in self.meta:
                    raise RuntimeError(f"duplicate {key}")
                if family=="CVD" and params=="segment_base":
                    value=(2*bars.taker_buy_volume-bars.volume).rolling(max(1,60//tf)).sum()
                    params="trailing_60s_base"
                if family=="SWING_LOW_LINE":
                    value=pd.Series(np.nan,index=self.index)
                self.meta[key]=params
                if not isinstance(value,pd.Series):
                    value=pd.Series(value,index=self.index)
                v=value.reindex(self.sampled).to_numpy(dtype=np.float32,na_value=np.nan)
                valid=np.isfinite(v)
                if family not in family_mask:
                    family_mask[family]=valid.copy()
                else:
                    family_mask[family]|=valid
                variants.append((coin,period,tf,family,params,int(valid.sum()),len(valid)))
        mod._Output=Sink
        mod.feature_frame(bars,f"{tf}s")
        for family,valid in family_mask.items():
            n=int(valid.sum())
            facts.append((coin,period,tf,family,n,len(valid),stamps[valid][0] if n else None,stamps[valid][-1] if n else None))
    pd.DataFrame(facts,columns=["coin","period","tf","family","rows_available","total_rows","first_ts","last_ts"]).to_parquet(dest/(source.stem+".parquet"),index=False)
    sub=out/"variants"
    sub.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(variants,columns=["coin","period","tf","family","variant","finite","total"]).to_parquet(sub/(source.stem+".parquet"),index=False)
    print(f"CATALOGUE {source.stem} {len(facts)} family-clock rows; {hours}h probe",flush=True)
if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("source",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--hours",type=int,required=True)
    args=parser.parse_args()
    run(args.source,args.out,args.hours)

