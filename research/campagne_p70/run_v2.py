"""P70 pilot with nested marginal estimation and a fixed continuation gate."""
from models import limit_cpu
CPU=limit_cpu()
from models import Design, Price, Ordinal, Copula, class_bounds, empirical_support, quantile, CUTS, price
from pathlib import Path
import json, time, hashlib, traceback
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from scipy.stats import kstest
from threadpoolctl import threadpool_limits

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
RUN=OUT/'run2'; RUN.mkdir(exist_ok=True)
SHA='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
def dump(name,obj): (RUN/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf8')

def marginals(tr,q,deadline):
    design=Design().fit(tr); X=design.transform(tr); Z=design.transform(q)
    p=Price().fit(tr,X,deadline); g=Ordinal().fit(X,tr.discount.to_numpy(float),deadline)
    lo,hi,mu,sig=p.bounds(q,Z); prob=g.probs(Z)
    return lo,hi,mu,sig,prob,dict(price=p.info,ordinal=g.info),design,X,Z

def fit_fold(tr,q,deadline,fold):
    n=len(tr); ul=np.empty(n); uh=np.empty(n); vl=np.empty(n); vh=np.empty(n); gap=np.empty(n)
    inner=[]
    for j,(a,b) in enumerate(KFold(3,shuffle=True,random_state=700319+fold).split(tr),1):
        train=tr.iloc[a].copy(); hold=tr.iloc[b].copy(); y=hold.discount.to_numpy(float); hold['discount']=np.nan
        lo,hi,mu,sig,prob,info,_,_,_=marginals(train,hold,deadline)
        ul[b]=lo; uh[b]=hi; vl[b],vh[b]=class_bounds(prob,y)
        gap[b]=np.log(price(hold))-mu; inner.append(info)
        print('fold',fold,'inner',j,'complete',flush=True)
    common=Copula().fit(ul,uh,vl,vh,deadline)
    groups={}
    train_missing=tr.km.isna().to_numpy()
    query_missing=q.km.isna().to_numpy()
    rank=np.empty(len(q)); rowweights=np.empty((len(q),4))
    for missing in [False,True]:
        mask=train_missing==missing
        cop=Copula().fit(ul[mask],uh[mask],vl[mask],vh[mask],deadline,prior=common.w)
        groups[str(missing)]=dict(info=cop.info,weights=cop.w.tolist(),n=int(mask.sum()))
    lo,hi,mu,sig,prob,info,design,X,Z=marginals(tr,q,deadline)
    support=empirical_support(tr.discount.to_numpy(float))
    # B1 uses only a cross-fitted price gap in addition to the common X.
    gm=float(gap.mean()); gs=max(float(gap.std()),1e-6)
    X1=__import__('scipy').sparse.hstack([X,((gap-gm)/gs)[:,None]],format='csr')
    Z1=__import__('scipy').sparse.hstack([Z,((np.log(price(q))-mu-gm)/gs)[:,None]],format='csr')
    control=Ordinal().fit(X1,tr.discount.to_numpy(float),deadline); prob1=control.probs(Z1)
    for missing in [False,True]:
        use=query_missing==missing
        cop=Copula(); cop.w=np.array(groups[str(missing)]['weights'])
        if use.any(): rank[use],rowweights[use]=cop.median_rank(lo[use],hi[use])
    base=quantile(prob,np.full(len(q),.5),support)
    direct=quantile(prob1,np.full(len(q),.5),support)
    joint=quantile(prob,rank,support)
    assert np.isfinite(np.column_stack([base,direct,joint])).all()
    assert np.all(np.diff(np.cumsum(prob,axis=1),axis=1)>=-1e-12)
    assert abs(prob.sum(1)-1).max()<1e-12 and abs(prob1.sum(1)-1).max()<1e-12
    assert np.all((rank>=0)&(rank<=1))
    # Check the median against the empirical class CDF, including ties.
    def check_median(ps,rs,ys):
        worst=0.
        for i,(r,y) in enumerate(zip(rs,ys)):
            below=at=0.
            for j,values in enumerate(support):
                if len(values):
                    below+=ps[i,j]*np.searchsorted(values,y,side='left')/len(values)
                    at+=ps[i,j]*np.searchsorted(values,y,side='right')/len(values)
                else:
                    low=0. if j==0 else CUTS[j-1]; high=CUTS[j] if j<len(CUTS) else 100.
                    f=float(np.clip((y-low)/max(high-low,1e-12),0,1)); below+=ps[i,j]*f; at+=ps[i,j]*f
            worst=max(worst,below-r,r-at)
        return worst
    medcheck=max(check_median(prob,np.full(len(q),.5),base),
                 check_median(prob1,np.full(len(q),.5),direct),check_median(prob,rank,joint))
    assert medcheck<1e-8,medcheck
    return dict(B0=base,B1=direct,B2=joint),dict(price_lo=lo,price_hi=hi,price_mu=mu,price_sigma=sig,
        ordinal=prob,control_ordinal=prob1,rank=rank,rowweights=rowweights),dict(inner=inner,outer=info,control=control.info,
        copula=groups,common=common.info,common_weights=common.w.tolist(),median_violation=float(max(0,medcheck)),
        max_probability_sum_error=float(abs(prob.sum(1)-1).max()))

def main():
    start=time.perf_counter(); deadline=start+2050
    path=ROOT/'data/train.csv'; assert hashlib.sha256(path.read_bytes()).hexdigest()==SHA
    d=pd.read_csv(path,usecols=lambda c:c!='n_messages'); assert len(d)==5000 and d.id.is_unique
    with np.load(ROOT/'research/campagne_p45/oof_aligned.npz',allow_pickle=False) as z:
        assert np.array_equal(z['id'],d.id.to_numpy(dtype=str)); baseline=z['adaptive'].copy(); fold=z['fold'].copy()
    splits=list(KFold(5,shuffle=True,random_state=220319).split(d))
    for j,(_,iv) in enumerate(splits,1): assert np.array_equal(np.flatnonzero(fold==j),iv)
    scores=[]
    for j,(it,iv) in enumerate(splits,1):
        if time.perf_counter()>deadline: raise TimeoutError('P70 budget')
        t=time.perf_counter(); tr=d.iloc[it]; tr=tr[tr.price_firm.eq(0)].copy()
        q=d.iloc[iv].copy(); flex=q.price_firm.eq(0).to_numpy(); query=q.loc[flex].copy(); query['discount']=np.nan
        pp,dist,info=fit_fold(tr,query,deadline,j)
        pred={k:np.zeros(len(q)) for k in pp}
        for k in pred: pred[k][flex]=pp[k]
        pred['s11']=baseline[iv]; y=q.discount.to_numpy(float)
        mae={k:float(abs(y-v).mean()) for k,v in pred.items()}; scores.append(mae)
        np.savez_compressed(RUN/f'fold_{j}.npz',idx=iv,flex=flex,**pred,**dist)
        dump(f'fold_{j}_fit.json',info)
        elapsed=time.perf_counter()-start; secs=time.perf_counter()-t
        dump('progress.json',dict(completed=j,seconds=elapsed,scores=scores,last_fold_seconds=secs,cpu_affinity=CPU))
        print('fold',j,'MAE',mae,'seconds',round(secs,1),flush=True)
        if j==1:
            projection=elapsed+4*secs*1.15
            gate=mae['s11']-mae['B2']>=.03 and mae['B2']<mae['B1'] and projection<2050
            dump('gate.json',dict(passed=bool(gate),projected_seconds=projection,mae=mae))
            if not gate:
                dump('status.json',dict(status='pilot_not_extended',completed=1,seconds=elapsed)); return
    dump('status.json',dict(status='five_folds_complete',completed=5,seconds=time.perf_counter()-start))

if __name__=='__main__':
    try:
        with threadpool_limits(limits=1): main()
    except Exception as e:
        dump('error.json',dict(type=type(e).__name__,message=str(e),traceback=traceback.format_exc())); raise
