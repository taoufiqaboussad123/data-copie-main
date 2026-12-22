"""Separate spatial gate, secondary atom, and conditional-tail score offsets."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,importlib.util,json,time
R=Path(__file__).resolve().parents[1];D=R/'p137_work';O=R/'deliverables/P137'
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
s=load('p133_core',R/'p133_work/run.py');core=s.core;cal=s.cal;p=s.p
import numpy as np,pandas as pd
from scipy.special import logit,expit
from scipy.spatial.distance import cdist
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
from concurrent.futures import ProcessPoolExecutor
IX=[1,2,4,5,6,7,19,20,21,22,23,24,25]
def stages(F):
    a=F[:,0];b=F[:,1];return np.clip(np.c_[a,(b-a)/np.maximum(1-a,1e-9),(F[:,2:]-b[:,None])/np.maximum(1-b[:,None],1e-9)],.005,.995)
def features(tr,q,A,B,M,Y,elig):
    t=q.seller_id.to_numpy();u=tr.seller_id.to_numpy();a=tr[['lat','lon']].to_numpy(float);b=q[['lat','lon']].to_numpy(float)
    residual=(Y-M)*elig;info=M*(1-M)*elig
    # using a fixed 6 eligible equivalent pseudo observations at max variance/approx .2
    ridge=1.2
    res=[];ca=tr.city.to_numpy();cb=q.city.to_numpy()
    for lo in range(0,len(q),128):
        sl=slice(lo,min(lo+128,len(q)));geo=cdist(b[sl],a,'sqeuclidean');g=cdist(B[sl][:,IX],A[:,IX],'sqeuclidean')/len(IX)
        valid=(cb[sl,None]==ca[None,:])&(t[sl,None]!=u[None,:]);reg=(tr.price_firm.to_numpy()[None,:]==q.price_firm.to_numpy()[sl,None])&(tr.seller_type.to_numpy()[None,:]==q.seller_type.to_numpy()[sl,None])
        w=valid*np.exp(-g/1.5)*(.25+.75*reg);prior=(w@residual)/(w@info+ridge);out=[]
        for h in s.SCALE:
            ww=w*np.exp(-.5*geo/h**2);I=ww@info;local=(ww@residual)/(I+ridge)
            out.append(np.clip(local-prior*I/(I+ridge),-3,3))
        out.append(np.clip(prior,-3,3));res.append(np.stack(out,axis=2))
    return np.concatenate(res)
def solve(X,P,Y,W,prior,lam):
    z=logit(P);W=W/max(W.sum(),1e-12)
    def fn(x):
        q=z+X@x;delta=x-prior;loss=np.sum(W*(np.logaddexp(0,q)-Y*q))+lam*delta@delta
        g=np.einsum('nkj,nk->j',X,W*(expit(q)-Y))+2*lam*delta
        return loss,g
    ans=minimize(fn,prior,jac=True,method='SLSQP',bounds=[(0,1.5)]*len(prior),constraints=[dict(type='ineq',fun=lambda x:2.-x.sum(),jac=lambda x:-np.ones_like(x))],options=dict(ftol=1e-11,maxiter=150))
    assert ans.success and ans.x.sum()<=2+1e-8,ans.message
    return ans.x
def recombine(base,offset,gate,tail):
    M=stages(base)
    H=M.copy()
    if gate:H[:,:2]=expit(logit(M[:,:2])+offset[:,:2])
    if tail:H[:,2:]=expit(logit(M[:,2:])+offset[:,2:])
    a,b=H[:,0],H[:,0]+(1-H[:,0])*H[:,1]
    F=np.c_[a,b,b[:,None]+(1-b[:,None])*H[:,2:]]
    # This projection operates on CDF not classes; endpoints and gap respected.
    iso=IsotonicRegression(increasing=True,y_min=0,y_max=1);w=np.r_[np.diff(cal.GRID),.1]
    F=np.vstack([iso.fit_transform(cal.GRID,row,sample_weight=w) for row in F]);F[:,-1]=1.
    assert np.isfinite(F).all() and (np.diff(F,axis=1)>=-1e-9).all()
    return F
def job(f):
    it,iv,zi,zq,ext=cal.read_archive(f);d=core.d;tr,q=d.iloc[it],d.iloc[iv];assert not set(tr.seller_id)&set(q.seller_id);A,B=cal.contextual(tr,q,zi,zq)
    def get(path,key):
        with np.load(R/path) as z:
            assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv)
            return z[key].astype(float)
    M=stages(get(f'p131_work/cdf_{f}.npz','meta'));base=get(f'p116_work/cdf_{f}.npz','F');C=get(f'p106_work/group_cdf_{f}.npz','pool_control');old=get(f'p133_work/cdf_{f}.npz','regime_cdf')
    y=tr.discount.to_numpy();Y=(y[:,None]<=cal.CUT+1e-10).astype(float);elig=np.c_[np.ones(len(tr)),y>0,np.broadcast_to(y[:,None]>.3,Y[:,2:].shape)].astype(float)
    X=features(tr,tr,A,A,M,Y,elig);Z=features(tr,q,A,B,M,Y,elig)
    rg=s.regime(tr);rq=s.regime(q);offset=np.zeros((len(q),len(cal.CUT)));report={}
    for k,ix in [('zero',slice(0,1)),('atom',slice(1,2)),('tail',slice(2,None))]:
        W=elig[:,ix]*np.r_[np.diff(cal.CUT),2.][None,ix]*(.30+np.exp(-((M[:,ix]-.5)/.28)**2));P=M[:,ix];T=Y[:,ix];a=X[:,ix]
        g=solve(a,P,T,W,s.PRIOR,.003);c=np.tile(g,(4,1))
        for j in range(4):
            i=rg==j
            if (W[i].sum(1)>0).sum()>=100:c[j]=solve(a[i],P[i],T[i],W[i],g,.008)
        offset[:,ix]=np.einsum('nkj,nj->nk',Z[:,ix],c[rq])
        report[k]=dict(global_weights=g.tolist(),regime=c.tolist())
    off=np.vstack([np.interp(cal.GRID,cal.CUT,row) for row in offset])
    F=recombine(base,off,True,True);Fg=recombine(base,off,True,False);Ft=recombine(base,off,False,True)
    models={'hurdle_gate_pool':.5*(Fg+C),'hurdle_tail_pool':.5*(Ft+C),'hurdle_full_pool':.5*(F+C),'hurdle_p133_pool':.25*(F+old)+.5*C}
    o=pd.read_csv(R/f'p133_work/group_{f}.csv');assert np.array_equal(o.idx,iv) and np.array_equal(o.id,q.id) and np.allclose(o.y,q.discount)
    for k,v in models.items():o[k]=cal.median(v)
    o.to_csv(D/f'group_{f}.csv',index=False);np.savez_compressed(D/f'cdf_{f}.npz',it=it,iv=iv,grid=cal.GRID,full=F.astype('float32'),gate=Fg.astype('float32'),tail=Ft.astype('float32'),offset=offset.astype('float32'))
    (D/f'fit_{f}.json').write_text(json.dumps(report,indent=2))
    print(f,{k:float(abs(o.y-o[k]).mean()) for k in ['adaptive_regime_pool',*models]},flush=True)
if __name__=='__main__':
    fs=[int(x) for x in sys.argv[1:]] or [1,3]
    with ProcessPoolExecutor(max_workers=min(2,len(fs))) as ex:list(ex.map(job,fs))
