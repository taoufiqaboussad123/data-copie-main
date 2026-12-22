"""Learn a regularized multiscale spatial residual field from reference residuals."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,importlib.util,json
R=Path(__file__).resolve().parents[1]
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
p=load('p131_core',R/'p131_work/run.py');core=p.core;cal=p.cal
import numpy as np,pandas as pd
from scipy.spatial.distance import cdist
from scipy.optimize import minimize
from concurrent.futures import ProcessPoolExecutor
D=R/'p133_work';O=R/'deliverables/P133'
SCALE=[.004,.008,.015,.025,.05]
PRIOR=np.array([0.,.5,0.,.5,0.,0.])
def features(tr,q,A,B,res):
    s=tr.seller_id.to_numpy();t=q.seller_id.to_numpy();a=tr[['lat','lon']].to_numpy(float);b=q[['lat','lon']].to_numpy(float)
    ix=[1,2,4,5,6,7,19,20,21,22,23,24,25];x=A[:,ix];z=B[:,ix];rr=[]
    for lo in range(0,len(q),128):
        sl=slice(lo,min(lo+128,len(q)));geo=cdist(b[sl],a,'sqeuclidean');g=cdist(z[sl],x,'sqeuclidean')/len(ix)
        valid=(tr.city.to_numpy()[None,:]==q.city.to_numpy()[sl,None])&(t[sl,None]!=s[None,:])
        regime=(tr.price_firm.to_numpy()[None,:]==q.price_firm.to_numpy()[sl,None])*(tr.seller_type.to_numpy()[None,:]==q.seller_type.to_numpy()[sl,None])
        w=valid*np.exp(-g/1.5)*(.25+.75*regime)
        wm=w.sum(1);prior=(w@res)/np.maximum(wm[:,None]+6,1e-12)
        fs=[]
        for h in SCALE:
            pp=w*np.exp(-.5*geo/h**2);n=pp.sum(1)
            est=(pp@res)/(n[:,None]+6);fs.append(est-prior*n[:,None]/(n[:,None]+6))
        fs.append(prior)
        rr.append(np.stack(fs,axis=2))
    return np.concatenate(rr)
def solve(Z,Y,W,prior,lam):
    W=W/W.sum()
    Q=np.einsum('nkj,nk,nkl->jl',Z,W,Z);b=np.einsum('nkj,nk,nk->j',Z,W,Y)
    def fn(x):
        d=x-prior
        return float(x@Q@x-2*b@x+lam*(d@d)),2*(Q@x-b+lam*d)
    r=minimize(fn,prior,jac=True,method='SLSQP',bounds=[(0,1.5)]*len(prior),constraints=[{'type':'ineq','fun':lambda x:2.-x.sum(),'jac':lambda x:-np.ones_like(x)}],options={'ftol':1e-12,'maxiter':150})
    assert r.success and r.x.sum()<=2+1e-8
    return r.x
def regime(q):
    return np.where(q.price_firm.eq(1),0,np.where(q.km.isna(),3,np.where(q.seller_type.eq('dealer'),2,1)))
def job(f):
    it,iv,zi,zq,ext=cal.read_archive(f);d=core.d;tr,q=d.iloc[it],d.iloc[iv];assert not set(tr.seller_id)&set(q.seller_id)
    A,B=cal.contextual(tr,q,zi,zq)
    with np.load(R/f'p131_work/cdf_{f}.npz') as z:
        assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv);M=z['meta'].astype(float);P131=z['contrast'].astype(float)
    Y=(tr.discount.to_numpy()[:,None]<=cal.CUT[None,:]+1e-10).astype(float);res=Y-M
    X=features(tr,tr,A,A,res);Z=features(tr,q,A,B,res)
    W=np.r_[np.diff(cal.CUT),2.][None,:]*(.30+np.exp(-((M-.5)/.22)**2))
    g=solve(X,res,W,PRIOR,.0007)
    c=np.tile(g,(4,1));rr=regime(tr);rq=regime(q)
    for j in range(4):
        i=rr==j
        if i.sum()>=100:c[j]=solve(X[i],res[i],W[i],g,.002)
    with np.load(R/f'p116_work/cdf_{f}.npz') as z:
        assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv);base=z['F'].astype(float)
    with np.load(R/f'p106_work/group_cdf_{f}.npz') as z:
        assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv);C=z['pool_control'].astype(float)
    # P131 cached reference CDF in float32 can induce tiny differences.
    parity=np.max(abs(p.correct(base,np.einsum('nkj,j->nk',Z,PRIOR))-P131))
    assert parity<1e-6,parity
    F=p.correct(base,Z@g);V=p.correct(base,np.einsum('nkj,nj->nk',Z,c[rq]))
    a=pd.read_csv(R/f'p131_work/group_{f}.csv');assert np.array_equal(a.idx,iv) and np.array_equal(a.id,q.id) and np.allclose(a.y,q.discount)
    a['adaptive_global']=cal.median(F);a['adaptive_regime']=cal.median(V);a['adaptive_global_pool']=cal.median(.5*(F+C));a['adaptive_regime_pool']=cal.median(.5*(V+C))
    a.to_csv(D/f'group_{f}.csv',index=False);np.savez_compressed(D/f'cdf_{f}.npz',it=it,iv=iv,grid=cal.GRID,global_cdf=F.astype('float32'),regime_cdf=V.astype('float32'))
    (D/f'fit_{f}.json').write_text(json.dumps({'prior':PRIOR.tolist(),'global':g.tolist(),'regime':c.tolist(),'p131_parity':float(parity)},indent=2))
    print(f,g,c,{'parity':float(parity),**{k:float(abs(a.y-a[k]).mean()) for k in ['nonlinear_pool','contrast_pool','adaptive_global_pool','adaptive_regime_pool']}},flush=True)
    return a
if __name__=='__main__':
    fs=[int(s) for s in sys.argv[1:]] or [1,3]
    with ProcessPoolExecutor(max_workers=min(2,len(fs))) as ex:list(ex.map(job,fs))
