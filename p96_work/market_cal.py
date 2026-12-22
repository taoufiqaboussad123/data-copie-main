import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'deliverables/P95'));sys.path.insert(0,str(ROOT/'p95_work'))
from aligned import matrices_for
from p95_core import *
from tail_specialist import fit_distribution
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor

def ordcal(C,y,p,D,pv,qanchor,focus=False):
    r=len(CUTS)
    def xx(a,p):
        c=np.tile(CUTS,len(a));v=np.repeat(p,r)
        return np.column_stack([np.repeat(a,r,axis=0),c,np.log1p(c),c-v,np.log1p(c)-np.log1p(v)])
    W=np.ones((len(p),r))
    if focus:W=.25+np.exp(-np.abs(np.log1p(p[:,None])-np.log1p(CUTS)[None,:])/.55)*2
    m=HistGradientBoostingClassifier(max_iter=135,max_leaf_nodes=19,min_samples_leaf=90,l2_regularization=15,
         learning_rate=.055,monotonic_cst=[0]*C.shape[1]+[1]*4,random_state=95)
    m.fit(xx(C,p),(y[:,None]<=CUTS).ravel(),sample_weight=W.ravel()/W.mean())
    da=D.copy();da[:,:3]=np.maximum(0,da[:,:3]+(qanchor-pv)[:,None])
    F=np.maximum.accumulate(m.predict_proba(xx(da,qanchor))[:,1].reshape(len(da),r),axis=1)
    return median(np.array([np.interp(GRID,CUTS,f) for f in F]))

def pred_market(C,y,p,D,pv,T4,P94,M,Mq):
    X=np.column_stack([C,M]);V=np.column_stack([D,Mq])
    K=np.column_stack([C[:,:37],M]);Kq=np.column_stack([D[:,:37],Mq])
    ans={}
    for name,x,v in [('full',X,V),('reduced',K,Kq)]:
        for w in [1.,3.,6.]:
            ans[f'log_{name}_{w}']=median(fit_distribution(x,y,p,v,pv,'log',weight=w,lam=.06))
        ans[f'ord_{name}']=ordcal(x,y,p,v,pv,.5*(T4+P94))
        ans[f'focused_{name}']=ordcal(x,y,p,v,pv,.5*(T4+P94),True)
    for name,trg in [('raw',y-p),('log',np.log1p(y)-np.log1p(p))]:
        for w in [1.,4.]:
            model=HistGradientBoostingRegressor(loss='absolute_error',max_iter=125,max_leaf_nodes=11,min_samples_leaf=35,
                learning_rate=.05,l2_regularization=12,random_state=96).fit(X,trg,sample_weight=np.where(C[:,5]>0,w,1))
            r=model.predict(V)
            ans[f'lad_{name}_{w}']=np.maximum(0,pv+r if name=='raw' else np.expm1(np.log1p(pv)+r))
    return ans

def run(job):
    s,f=job;d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,A,C,p,B,D,pv,y,T4=matrices_for(s,f,d)
    zz=[np.load(ROOT/f'p96_work/market_{s}_{f}_{k}.npz') for k in range(5)]
    ii=np.concatenate([z['iv'] for z in zz[:4]]);order=np.argsort(ii)
    assert np.array_equal(ii[order],it) and np.array_equal(zz[4]['iv'],iv)
    M=np.concatenate([z['M'] for z in zz[:4]])[order];Mq=zz[4]['M']
    ref=pd.read_csv(ROOT/f'deliverables/P95/oof_{s}.csv').set_index('idx').loc[iv]
    out=pred_market(C,y,p,D,pv,T4,ref.P94.to_numpy(),M,Mq)
    yv=d.discount.iloc[iv].to_numpy();pd.DataFrame(dict(idx=iv,fold=f,y=yv,P95=ref.P95.to_numpy(),P94=ref.P94.to_numpy(),**out)).to_csv(ROOT/f'p96_work/mktcal_{s}_{f}.csv',index=False)
    print(s,f,' '.join(f'{k}:{abs(yv-v).mean():.5f}' for k,v in out.items()),flush=True)
if __name__=='__main__':
    import time
    jj=[(s,f) for s in (84471613,84471614) for f in range(1,6)]
    with ProcessPoolExecutor(max_workers=5) as ex:
        pending=set(jj);active=[]
        while pending:
            for j in list(pending):
                s,f=j
                if all((ROOT/f'p96_work/market_{s}_{f}_{k}.npz').exists() for k in range(5)):
                    active.append(ex.submit(run,j));pending.remove(j)
            if pending:time.sleep(1)
        for a in active:a.result()
