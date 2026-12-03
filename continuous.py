"""Carry pending pivots and unfinished close-to-close legs across adjacent partitions."""
import numpy as np
import pandas as pd
from numba import njit
from turns import atr60,transform,dense_prices,directional,pulls

@njit(cache=True)
def advance(px,thr,ts,state):
    trend,h,ht,hr,l,lt,lr=state
    out=np.empty((len(px),6))
    k=0
    for i in range(len(px)):
        p,r=px[i],thr[i]
        if not np.isfinite(p):
            continue
        if not np.isfinite(h):
            if not (r>0):
                continue
            h=l=p
            ht=lt=ts[i]
            hr=lr=r
        if trend>=0 and p>h:
            h,ht,hr=p,ts[i],r
        if trend<=0 and p<l:
            l,lt,lr=p,ts[i],r
        if trend>=0 and hr>0 and h-p>=hr:
            out[k]=np.array([ht,ts[i],-1.,h,p,hr])
            k+=1
            trend=-1
            l,lt,lr=p,ts[i],r
        elif trend<=0 and lr>0 and p-l>=lr:
            out[k]=np.array([lt,ts[i],1.,l,p,lr])
            k+=1
            trend=1
            h,ht,hr=p,ts[i],r
    return out[:k],np.array([trend,h,ht,hr,l,lt,lr])

def initial():
    return np.array([0.,np.nan,0.,np.nan,np.nan,0.,np.nan])

class Tape:
    def __init__(self):
        self.state={}
        self.pending={}
        self.tail={}
        self.recent=None
        self.end=None
    def add(self,sparse,start_s,end_s):
        if self.end is not None and start_s!=self.end+1:
            raise ValueError("Nonadjacent history requires an explicit segment reset")
        full=dense_prices(sparse[["bucket","open","high","low","close"]],start_s,end_s)
        if self.recent is not None:
            full=pd.concat([self.recent,full])
            full["close"]=full.close.ffill()
            for k in ("open","high","low"):
                full[k]=full[k].fillna(full.close)
        self.recent=full[["open","high","low","close"]].iloc[-61:].copy()
        full["atr"]=atr60(full)
        full=full.loc[start_s:]
        self.end=end_s
        outputs={}
        for tf in (1,5,15,30):
            bar=transform(full,tf)
            px=bar.close.to_numpy()
            ts=bar.index.to_numpy(dtype=np.int64)*1000+999
            hist=pd.Series(px,index=ts)
            if tf in self.tail:
                hist=pd.concat([self.tail[tf],hist])
            oldest=ts[-1]
            for kind,values in (("bp",(20,30,60,100)),("atr60s",(1,2,3,5))):
                for v in values:
                    key=(tf,f"{v}{kind}")
                    threshold=px*v/10000 if kind=="bp" else bar.atr.to_numpy()*v
                    ev,st=advance(px,threshold,ts,self.state.get(key,initial()))
                    self.state[key]=st
                    old=self.pending.get(key)
                    if old is not None:
                        ev=np.vstack((old,ev))
                    if len(ev):
                        self.pending[key]=ev[-1:].copy()
                        oldest=min(oldest,int(ev[-1,0]))
                    for ix in (2,5):
                        if np.isfinite(st[ix]):
                            if (ix==2 and st[0]>=0) or (ix==5 and st[0]<=0):
                                if st[ix]>0:
                                    oldest=min(oldest,int(st[ix]))
                    if len(ev)<2:
                        continue
                    loc=hist.index.get_indexer(ev[:,0].astype("int64"))
                    if (loc<0).any():
                        raise ValueError("Incomplete price path for a cross-period leg")
                    output=pd.DataFrame(ev[:-1],columns=["pivot_ts","confirmation_ts","next_direction","pivot_price","confirmation_price","threshold_price"])
                    for col in ("pivot_ts","confirmation_ts","next_direction"):
                        output[col]=output[col].astype("int64")
                    output["leg_bp"]=np.abs(ev[1:,3]/ev[:-1,3]-1)*10000
                    output["leg_seconds"]=(ev[1:,0]-ev[:-1,0])/1000
                    output["max_pullback_bp"]=pulls(hist.to_numpy(),loc,ev[:,2])[:-1]
                    outputs[key]=output
            self.tail[tf]=hist.loc[oldest:].copy()
        return outputs

def selftest():
    rng=np.random.default_rng(42)
    px=100*np.exp(np.cumsum(rng.normal(0,.001,10000)))
    thr=np.full(len(px),.17)
    ts=np.arange(len(px),dtype=np.int64)*1000+999
    ref,cf,side=directional(px,thr)
    state=initial()
    parts=[]
    for ix in np.array_split(np.arange(len(px)),17):
        v,state=advance(px[ix],thr[ix],ts[ix],state)
        parts.append(v)
    allrows=np.vstack(parts)
    np.testing.assert_array_equal(allrows[:,0],ts[ref])
    np.testing.assert_array_equal(allrows[:,1],ts[cf])
    np.testing.assert_array_equal(allrows[:,2],side)
    print(f"chunk invariance verified on {len(ref)} confirmations",flush=True)
if __name__=="__main__":
    selftest()

