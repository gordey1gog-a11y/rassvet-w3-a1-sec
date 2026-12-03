"""Quarter-ahead fitted deciles, pairs/triples, boosted trees and registered hypotheses."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from lightgbm import LGBMRegressor
from forward import FEATURES

@dataclass
class Rule:
    name:str
    side:int
    terms:list
    model:object=None
    kind:str="terms"
    leaf:int=0
    boundary:float=0.

def apply(rule,x):
    if rule.kind=="tree":
        v=rule.model.apply(x.fillna(rule.model.a1_medians).to_numpy())
        return v==rule.leaf
    if rule.kind=="boost":
        v=rule.model.predict(x.to_numpy())
        return v>=rule.boundary if rule.side==1 else v<=rule.boundary
    result=np.ones(len(x),dtype=bool)
    for field,sign,cut in rule.terms:
        v=x[field].to_numpy()
        if sign=="<=":
            result &= v<=cut
        elif sign=="<":
            result &= v<cut
        elif sign==">":
            result &= v>cut
        else:
            result &= v>=cut
    return result
def register():
    return [Rule("H6_burst_long",1,[("volume_burst",">=",2),("taker_share",">",0)]),
            Rule("H6_burst_short",-1,[("volume_burst",">=",2),("taker_share","<",0)]),
            Rule("retake_low",1,[("lower_reclaim",">",0)]),
            Rule("retake_high",-1,[("upper_reclaim",">",0)])]
def fit(train,y,boost=True):
    x=train[FEATURES]
    rules=[]
    cap=0
    for field in FEATURES:
        value=x[field]
        if value.notna().sum()<2:
            continue
        limits=value.quantile([.1,.9])
        for tail,sign,cut in (("low","<=",limits.loc[.1]),("high",">=",limits.loc[.9])):
            m=(value<=cut if sign=="<=" else value>=cut).to_numpy()
            if not m.any():
                continue
            avg=np.nanmean(y[m])
            rules.append(Rule(f"decile_{field}_{tail}",1 if avg>=0 else -1,[(field,sign,float(cut))]))
            cap+=2
    med=x.median().fillna(0)
    a=x.fillna(med).to_numpy()
    for depth in (2,3):
        model=DecisionTreeRegressor(max_depth=depth,min_samples_leaf=.01,random_state=20261203)
        model.fit(a,y)
        model.a1_medians=med
        tree=model.tree_
        def walk(node,terms):
            if tree.children_left[node]==tree.children_right[node]:
                sign=1 if tree.value[node].ravel()[0]>=0 else -1
                rules.append(Rule(f"tree{depth}_leaf{node}",sign,terms,model,"tree",node))
            else:
                col=FEATURES[tree.feature[node]]
                val=float(tree.threshold[node])
                walk(tree.children_left[node],terms+[(col,"<=",val)])
                walk(tree.children_right[node],terms+[(col,">",val)])
        walk(0,[])
        cap+=2*model.tree_.n_leaves
    shap={}
    if boost:
        mdl=LGBMRegressor(n_estimators=64,num_leaves=7,max_depth=3,learning_rate=.05,n_jobs=2,random_state=20261203,verbosity=-1,deterministic=True,force_col_wise=True)
        mdl.fit(x.to_numpy(),y)
        values=mdl.predict(x.to_numpy())
        contrib=mdl.booster_.predict(x.to_numpy()[::max(1,len(x)//2048)],pred_contrib=True)
        shap=dict(zip(FEATURES,map(float,np.abs(contrib[:,:-1]).mean(axis=0))))
        for side,q in ((1,.9),(-1,.1)):
            rules.append(Rule("boost_"+("long" if side==1 else "short"),side,[],mdl,"boost",boundary=float(np.quantile(values,q))))
        cap+=2
    rules.extend(register())
    cap+=len(register())
    return rules,cap,shap
def whole_day_targets(train,seed):
    # shift entire market days while retaining the same time-of-day sample.
    days=train.ts.to_numpy()//86400000
    slots=train.slot.to_numpy()
    unique=np.unique(days)
    if len(unique)<2:
        raise ValueError("Whole-day shift needs two days")
    rng=np.random.default_rng(seed)
    shift=int(rng.integers(1,len(unique)))
    shifted=unique[(np.searchsorted(unique,days)+shift)%len(unique)]
    lut=pd.Series((train.gross-train.carry).to_numpy(),index=pd.MultiIndex.from_arrays([days,slots]))
    return lut.reindex(pd.MultiIndex.from_arrays([shifted,slots])).to_numpy(),shift

