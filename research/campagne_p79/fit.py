"""Frozen P79 pilot; create predictions only, no outer evaluation."""
import time,json
from .nested import ROOT,OUT,CPU,sha,data
from research.campagne_p46.run import adaptive
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
from scipy import __version__ as scipy_version

def make_refs(d,train,query,baseline,block):
    assert 'discount' not in d and not np.intersect1d(train,query).size
    assert len(query)==len(baseline)
    # All comparisons require observed technical fields.
    rng=np.random.default_rng(790003+block)
    cols=['city','make','body_type','fuel','gearbox','seller_id','reg_year','km','price_firm']
    a={k:d[k].to_numpy() for k in cols}
    p=d.price_mad.where(d.price_mad>=1000,d.price_mad*1000).to_numpy(float)
    engine=d.engine_l.where(d.engine_l<=10,d.engine_l/1000).to_numpy(float)
    result=np.full((len(query),12),np.nan)
    table=d.iloc[train].groupby(['body_type','fuel','gearbox']).indices
    for row,i in enumerate(query):
        if a['price_firm'][i] or not np.isfinite(a['km'][i]):continue
        k=tuple(a[c][i] for c in ('body_type','fuel','gearbox'))
        if k not in table:continue
        idx=train[table[k]]
        ok=(np.abs(a['reg_year'][idx]-a['reg_year'][i])<=3)&(np.abs(a['km'][idx]-a['km'][i])<=40000)
        ok &= (np.abs(np.log(engine[idx]/engine[i]))<=np.log(1.25))&(a['seller_id'][idx]!=a['seller_id'][i])
        ix=idx[ok];local=a['city'][ix]==a['city'][i]
        loc,away=ix[local],ix[~local]
        m=len(loc);sellers=len(set(a['seller_id'][loc]))
        result[row,:3]=[m,sellers,len(away)]
        if m<5 or sellers<2 or len(away)<10:continue
        def indicators(left,right):
            assert len(left)==m and len(right)>=10
            assert not np.intersect1d(left,right).size
            price=p[i];pr=p[right]
            rank=((pr<price).sum()+.5*(pr==price).sum())/len(right)
            delta=(p[left]<price).mean()-(pr<price).mean()
            return [rank,np.log(price)-np.median(np.log(pr)),delta,delta*(rank-.5)]
        result[row,3:7]=indicators(loc,away)
        result[row,7]=np.log(m)
        if len(away)>=m+10:
            perm=rng.permutation(away)
            result[row,8:12]=indicators(perm[:m],perm[m:])
    z=pd.DataFrame(result,index=query,columns=['m','sellers','away','rank','gap','delta','interaction','log_m','r3','g3','d3','i3'])
    z['base']=baseline;z['block']=block
    return z

def solve(X,y):
    # Convex absolute loss. Continuation provides primal and dual proposals.
    # Certificate below concerns the original nonsmooth objective.
    mu=X.mean(axis=0);sd=X.std(axis=0)
    assert (sd>0).all()
    Z=(X-mu)/sd
    A=np.column_stack([np.ones(len(y)),Z])
    b=np.zeros(A.shape[1]);b[0]=np.median(y)
    lam=.01
    for eps in [1e-2,1e-4,1e-6,1e-8,1e-10]:
        def fun(b):
            e=y-A@b
            q=np.hypot(e,eps)
            grad=-(A.T@(e/q))/len(e)
            grad[1:]+=2*lam*b[1:]
            return q.mean()+lam*(b[1:]@b[1:]),grad
        fit=minimize(fun,b,jac=True,method='L-BFGS-B',options={'maxiter':2500,'gtol':1e-10,'ftol':1e-15,'maxls':100})
        b=fit.x
        e=y-A@b
        primal=abs(e).mean()+lam*(b[1:]@b[1:])
        u=e/np.hypot(e,eps)
        # Project to |u|<=1 and sum u=0 (unpenalised intercept).
        lo,hi=-2.,2.
        for _ in range(70):
            mid=(lo+hi)/2
            if np.clip(u-mid,-1,1).sum()>0:lo=mid
            else:hi=mid
        v=np.clip(u-hi,-1,1)/len(y)
        dual=y@v-np.sum((Z.T@v)**2)/(4*lam)
        assert abs(v.sum())<1e-11 and np.max(abs(v))<=1/len(y)+1e-14
        if -1e-10<=primal-dual<1e-6:break
    print('certificate',len(y),primal-dual,flush=True)
    assert -1e-10<=primal-dual<1e-6
    return mu,sd,b,dict(primal=primal,dual=dual,gap=primal-dual,epsilon=eps)

def main():
    start=time.monotonic()
    d,it,iv,splits=data()
    d.loc[iv,'discount']=np.nan
    assert d.discount.isna().sum()==1000
    path=ROOT/'research/campagne_p45/oof_aligned.npz'
    assert sha(path)=='22fcde6244e6816b4c668fc636c65220674396d5a37ba2a3ea1cc6fd1f2e78bc'
    with np.load(path,allow_pickle=False) as z:
        assert np.array_equal(iv,np.flatnonzero(z['fold']==1))
        s9=z['s9'][iv];s11=z['adaptive'][iv]
    with np.load(ROOT/'research/campagne_p22/fold_1.npz',allow_pickle=False) as z:
        assert np.array_equal(z['idx'],iv)
        assert np.allclose(.75*z['s8']+.25*z['shared'],s9,atol=1e-12,rtol=0)
    par=abs(adaptive(d.iloc[it].reset_index(drop=True),d.iloc[iv].reset_index(drop=True),s9)-s11).max()
    assert par<1e-10
    cov=d.drop(columns=['discount','id'])
    frames=[];runs=[]
    for j,(a,b) in enumerate(splits,1):
        with np.load(OUT/f'inner_{j}.npz',allow_pickle=False) as z:
            assert np.array_equal(z['fit'],a) and np.array_equal(z['cal'],b)
            frames.append(make_refs(cov,a,b,z['base'],j))
            runs.append(dict(block=j,n_fit=len(a),n_cal=len(b),eligible=int(frames[-1]['rank'].count()),common=int(frames[-1].r3.count()),
                             cpu=z['cpu'].tolist(),seconds=float(z['seconds'])))
    train=pd.concat(frames).sort_index()
    assert np.array_equal(train.index,it)
    query=make_refs(cov,it,iv,s11,0)
    assert len(query)==1000
    cols={'T1':['base','rank','gap','log_m'],'T2':['base','rank','gap','log_m','delta','interaction'],
          'T3':['base','r3','g3','log_m','d3','i3']}
    result={'T0':s11,'idx':iv,'eligible':query['rank'].notna().values,'common':query.r3.notna().values,'m':query.m.values}
    stats=dict(outer=1,outer_seed=220319,inner_seed=790001,cpu=CPU,runs=runs,parity=par,models={},versions=[np.__version__,pd.__version__,scipy_version])
    print(runs,'external support',result['eligible'].sum(),result['common'].sum(),flush=True)
    for arm,features in cols.items():
        for common in ([False,True] if arm!='T3' else [True]):
            name=arm+('_matched' if common and arm!='T3' else '')
            key='r3' if common else 'rank'
            g=train[train[key].notna()]; w=query[key].notna()
            y=d.loc[g.index,'discount'].to_numpy()-g.base.to_numpy()
            X=g[features].to_numpy()
            mu,sd,b,certificate=solve(X,y)
            change=b[0]+((query.loc[w,features].to_numpy()-mu)/sd)@b[1:]
            pred=s11.copy()
            pred[w]=np.clip(pred[w]+np.clip(change,-2,2),0,100)
            assert np.isfinite(pred).all() and np.array_equal(pred[~w],s11[~w])
            result[name]=pred
            stats['models'][name]=dict(features=features,n_fit=len(g),n_apply=int(w.sum()),n_capped=int((abs(change)>2).sum()),
                mean=mu.tolist(),sd=sd.tolist(),beta=b.tolist(),certificate=certificate)
    stats['fit_seconds']=time.monotonic()-start
    with (OUT/'predictions.npz').open('xb') as fp:np.savez_compressed(fp,**result)
    stats['predictions_sha256']=sha(OUT/'predictions.npz')
    with (OUT/'fit.json').open('x',encoding='utf8') as fp:json.dump(stats,fp,indent=2)
if __name__=='__main__':
    with threadpool_limits(1):main()
