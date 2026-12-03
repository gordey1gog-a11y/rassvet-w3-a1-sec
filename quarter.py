"""Freeze a training-only search per calendar quarter, then score real and day-shift targets."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from discovery import apply,fit,whole_day_targets,FEATURES

def load_train(files,cut):
    train=pd.concat([pd.read_parquet(p) for p in files],ignore_index=True)
    train=train[(train.ts<cut)&(train.resolved_ts<cut)&train.observed].sort_values("ts").reset_index(drop=True)
    return train
def fitted(train,seed):
    if seed==-1:
        y=(train.gross-train.carry).to_numpy()
        shift=0
    else:
        y,shift=whole_day_targets(train,seed)
    ok=np.isfinite(y)
    rules,n,shap=fit(train[ok],y[ok],boost=seed==-1)
    return rules,n,shap,shift
def cached_mask(rule,x,cache):
    if rule.kind=="tree":
        key=id(rule.model)
        if key not in cache:
            cache[key]=rule.model.apply(x.fillna(rule.model.a1_medians).to_numpy())
        return cache[key]==rule.leaf
    if rule.kind=="boost":
        key=id(rule.model)
        if key not in cache:
            cache[key]=rule.model.predict(x.to_numpy())
        return cache[key]>=rule.boundary if rule.side==1 else cache[key]<=rule.boundary
    return apply(rule,x)
def evaluate(coin,tf,quarter,train_files,test_files,out,seeds=20):
    cut=pd.Period(quarter,"Q").start_time.tz_localize("UTC").value//10**6
    train=load_train(train_files,cut)
    months=sorted(train.month.unique())
    if len(months)<12 or (pd.Period(months[-1],"M")-pd.Period(months[0],"M")).n+1!=len(months):
        return
    limit=pd.Period(quarter,"Q").start_time-pd.DateOffset(years=1)
    if pd.Timestamp(int(train.ts.min()),unit="ms").normalize()>limit.normalize():
        return
    small=pd.concat([pd.read_parquet(f,columns=["ts","gross","carry"]) for f in test_files],ignore_index=True)
    stamps=small.ts.to_numpy()
    if (np.diff(stamps)<=0).any():
        raise ValueError("Quarter tape is not ordered")
    days=stamps//86400000
    active_days=np.unique(days)
    if len(active_days)<2:
        return
    seeds_used=[-1]+list(range(20261203,20261203+seeds))
    frozen={}
    ledger=[]
    export=out/"models"/coin/quarter/str(tf)
    export.mkdir(parents=True,exist_ok=True)
    for seed in seeds_used:
        rules,n,shap,k=fitted(train,seed)
        frozen[seed]=rules
        if seed==-1:
            for rule in rules:
                if rule.kind=="boost":
                    rule.model.booster_.save_model(str(export/"boost.txt"))
                    break
            import joblib
            joblib.dump(rules,export/"all_rules.joblib",compress=3)
        ledger.append(dict(coin=coin,tf=tf,quarter=quarter,seed=seed,train_day_shift=k,configs_tried=n,training_rows=len(train),shap=shap,
           rules=[dict(name=r.name,side=r.side,terms=r.terms,kind=r.kind,leaf=r.leaf,boundary=r.boundary) for r in rules]))
    (export/"ledger.json").write_text(json.dumps(ledger,allow_nan=False),encoding="utf-8")
    daysums=[]
    gross=small.gross.to_numpy()
    carry=small.carry.to_numpy()
    for path in test_files:
        f=pd.read_parquet(path)
        # One day at a time bounds peak memory; every eligible test bar is evaluated.
        for day,bar in f.groupby(f.ts//86400000,sort=False):
            x=bar[FEATURES]
            local_ts=bar.ts.to_numpy()
            observed=bar.observed.to_numpy()
            for seed in seeds_used:
                delta=0
                if seed!=-1:
                    rng=np.random.default_rng(seed)
                    delta=int(rng.integers(1,len(active_days)))
                target_day=active_days[(np.searchsorted(active_days,day)+delta)%len(active_days)]
                lookup=local_ts+(target_day-day)*86400000
                ix=np.searchsorted(stamps,lookup)
                idx=np.minimum(ix,len(stamps)-1)
                ok=(ix<len(stamps))&(stamps[idx]==lookup)&np.isfinite(gross[idx])&observed
                cache={}
                for rule in frozen[seed]:
                    mask=cached_mask(rule,x,cache)&ok
                    if not mask.any():
                        continue
                    side=rule.side
                    gross_bp=side*gross[idx[mask]]
                    funding_bp=side*carry[idx[mask]]
                    net=gross_bp-funding_bp-16
                    daysums.append((coin,quarter,tf,seed,int(day),rule.name,int(mask.sum()),float(gross_bp.sum()),float(funding_bp.sum()),float(net.sum()),int((net>0).sum()),float(net[net>0].sum()),float(net[net<0].sum()),int((net<0).sum())))
            del x
    cols=["coin","fold","tf","seed","day","rule","n","gross_sum","funding_sum","net_sum","wins","win_sum","loss_sum","losses"]
    dest=out/"quarter_daily"
    dest.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(daysums,columns=cols).to_parquet(dest/f"{coin}_{quarter}_{tf}.parquet",index=False,compression="zstd")

