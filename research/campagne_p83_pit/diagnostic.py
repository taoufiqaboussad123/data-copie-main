"""PIT randomisés des trois classes P22, sans apprentissage."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import hashlib, json, time
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
SHA='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'

def main():
    start=time.perf_counter()
    path=ROOT/'data/train.csv'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==SHA
    d=pd.read_csv(path,usecols=['id','discount','price_firm','seller_type','seller_id','city','lat','lon'])
    with np.load(ROOT/'research/campagne_p45/oof_aligned.npz',allow_pickle=False) as z:
        assert np.array_equal(z['id'],d.id.to_numpy(dtype=str))
        fold=z['fold'].copy()
    n=len(d); p0=np.full(n,np.nan); pm=p0.copy()
    for f in range(1,6):
        with np.load(ROOT/f'research/campagne_p22/fold_{f}.npz',allow_pickle=False) as z:
            ix=z['idx']; assert np.array_equal(ix,np.flatnonzero(fold==f))
            p0[ix]=z['p0_shared']; pm[ix]=z['pm_shared']
    assert np.isfinite([p0,pm]).all() and np.all((p0>=0)&(p0<=1)&(pm>=0)&(pm<=1))
    y=d.discount.to_numpy(); assert not np.any((y>0)&(y<.3))
    L=p0+(1-p0)*pm
    cls=np.where(y==0,0,np.where(y==.3,1,2))
    edges=np.column_stack([np.zeros(n),p0,L,np.ones(n)])
    rng=np.random.default_rng(830083)
    def expected(c): return (edges[np.arange(n),c]+edges[np.arange(n),c+1])/2
    u=edges[np.arange(n),cls]+rng.random(n)*(edges[np.arange(n),cls+1]-edges[np.arange(n),cls])
    # Match S11 neighbourhood geometry, restricting to the same external fold.
    # The graph is for a descriptive dependence test, not a prediction rule.
    src=[]; dst=[]
    flex=d.price_firm.eq(0).to_numpy()
    for _,ix in d[flex].groupby(['city',fold[flex]]).groups.items():
        ix=np.asarray(ix); xy=d.loc[ix,['lat','lon']].to_numpy(float)
        valid=np.isfinite(xy).all(axis=1); ix=ix[valid]; xy=xy[valid]
        if len(ix)<2: continue
        tree=cKDTree(xy)
        for j,near in enumerate(tree.query_ball_point(xy,.04)):
            near=np.asarray(near,dtype=int)
            near=near[d.seller_id.to_numpy()[ix[near]]!=d.seller_id.to_numpy()[ix[j]]]
            order=np.lexsort((near,np.linalg.norm(xy[near]-xy[j],axis=1)))
            near=near[order[:20]]
            src.extend([ix[j]]*len(near)); dst.extend(ix[near].tolist())
    a=np.asarray(src,dtype=int); b=np.asarray(dst,dtype=int)
    assert len(a)>0 and np.all(fold[a]==fold[b])
    def stat(c):
        r=expected(c)-.5
        return float(np.mean(r[a]*r[b]))
    # Conditional label permutations preserve class frequencies in approximate
    # risk, city, seller type and external fold strata. No labels are fitted.
    strata=pd.DataFrame(dict(fold=fold,city=d.city,seller=d.seller_type,
        p0=np.minimum((p0*5).astype(int),4),L=np.minimum((L*5).astype(int),4)))
    groups=[np.asarray(v) for v in strata[flex].groupby(list(strata.columns),dropna=False).groups.values()]
    movable=sum(len(g) for g in groups if len(g)>1)
    null=[]
    for _ in range(999):
        c=cls.copy()
        for g in groups:
            if len(g)>1: c[g]=rng.permutation(cls[g])
        null.append(stat(c))
    null=np.asarray(null); obs=stat(cls); center=float(null.mean())
    p=(1+np.sum(abs(null-center)>=abs(obs-center)))/(len(null)+1)
    fold_stats=[]
    r=expected(cls)-.5
    for f in range(1,6):
        e=fold[a]==f
        fold_stats.append(dict(fold=f,edges=int(e.sum()),product=float(np.mean(r[a[e]]*r[b[e]]))))
    # Sensitivity to repeat sellers and finer risk matching. Select one row per
    # seller without looking at the target, then retain only edges between them.
    chosen=np.zeros(n,dtype=bool)
    for _,ix in d[flex].groupby('seller_id',dropna=False).groups.items():
        chosen[rng.choice(np.asarray(ix))]=True
    keep=chosen[a]&chosen[b]; aa=a[keep]; bb=b[keep]
    fine=strata.copy()
    fine['p0']=np.minimum((p0*10).astype(int),9)
    fine['L']=np.minimum((L*10).astype(int),9)
    gg=[np.asarray(v) for v in fine[chosen].groupby(list(fine.columns),dropna=False).groups.values()]
    obs2=float(np.mean(r[aa]*r[bb])); null2=[]
    for _ in range(999):
        c=cls.copy()
        for g in gg:
            if len(g)>1: c[g]=rng.permutation(cls[g])
        rr=expected(c)-.5
        null2.append(float(np.mean(rr[aa]*rr[bb])))
    null2=np.asarray(null2); center2=float(null2.mean())
    sensitivity=dict(sellers_selected=int(chosen.sum()),edges=int(len(aa)),
        movable=sum(len(g) for g in gg if len(g)>1),observed=obs2,null_mean=center2,
        null_interval=np.quantile(null2,[.025,.975]).tolist(),
        p_two_sided=float((1+np.sum(abs(null2-center2)>=abs(obs2-center2)))/1000))
    hist=np.histogram(u[flex],bins=np.linspace(0,1,11))[0].tolist()
    scores={}
    for name,prob,event in [('zero',p0,cls==0),('at_most_03',L,cls!=2)]:
        bins=[]
        for lo,hi in zip(np.arange(5)/5,np.arange(1,6)/5):
            m=flex&(prob>=lo)&((prob<hi) if hi<1 else (prob<=hi))
            if m.any(): bins.append(dict(n=int(m.sum()),pred=float(prob[m].mean()),obs=float(event[m].mean())))
        scores[name]=dict(brier=float(np.mean((prob[flex]-event[flex])**2)),bins=bins)
    result=dict(n=n,negotiable=int(flex.sum()),folds=5,seed=830083,
        classes=np.bincount(cls,minlength=3).tolist(),
        pit_deciles_negotiable=hist,spatial=dict(directed_edges=len(a),
        covered=int(len(np.unique(a))),movable=movable,observed=obs,
        null_mean=center,null_interval=np.quantile(null,[.025,.975]).tolist(),
        p_two_sided=float(p),permutations=999,fold_stats=fold_stats,
        one_per_seller_finer_risk=sensitivity),calibration=scores,
        seconds=time.perf_counter()-start)
    (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
