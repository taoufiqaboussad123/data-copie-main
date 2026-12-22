"""Empirical spatial covariance estimated only from internal cross-fitted residuals."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,importlib.util,json,time
R=Path(__file__).resolve().parents[1];D=R/'p136_work';O=R/'deliverables/P136'
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
s=load('p133_core',R/'p133_work/run.py');core=s.core;cal=s.cal;p=s.p
import numpy as np,pandas as pd
from scipy.spatial.distance import cdist
from scipy.optimize import nnls
from scipy.linalg import cho_factor,cho_solve
from concurrent.futures import ProcessPoolExecutor
SCALES=[.006,.012,.025,.008,.015,.025]
EDGES=np.array([0.,.004,.008,.015,.025,.05,.08])
IX=[1,2,4,5,6,7,19,20,21,22,23,24,25]
def covbasis(d2,ctx):
    out=[]
    for i,h in enumerate(SCALES):
        z=d2/(2*h*h)
        k=np.exp(-z)*(1-z if i>=3 else 1.)
        out.append(k*ctx)
    return np.stack(out,axis=-1)
def matrices(tr,q,A,B):
    d2=cdist(tr[['lat','lon']],q[['lat','lon']],'sqeuclidean')
    g=cdist(A[:,IX],B[:,IX],'sqeuclidean')/len(IX)
    eq=(tr.price_firm.to_numpy()[:,None]==q.price_firm.to_numpy()[None,:])&(tr.seller_type.to_numpy()[:,None]==q.seller_type.to_numpy()[None,:])
    # PSD mixture: overall local response and context-dependent deviations.
    ctx=(.30+.70*np.exp(-g/1.5))*(.35+.65*eq)
    return d2,covbasis(d2,ctx)
def stats(K,d2,Z,t):
    n=len(t);sel=np.triu(t.seller_id.to_numpy()[:,None]!=t.seller_id.to_numpy()[None,:],1)&(d2<EDGES[-1]**2)
    ij=np.where(sel);K=K[ij];dd=np.sqrt(d2[ij]);Y=np.sum(Z[ij[0]]*Z[ij[1]],axis=1)
    ix=np.clip(np.searchsorted(EDGES,dd,'right')-1,0,len(EDGES)-2)
    cnt=np.bincount(ix,minlength=len(EDGES)-1);w=1/np.maximum(cnt[ix],100);w=w/w.sum()
    Q=K.T@(w[:,None]*K);b=K.T@(w*Y)
    return Q,b,dict(pairs=int(len(Y)),bins=cnt.tolist(),moment=[float(np.mean(Y[ix==j])) if (ix==j).any() else None for j in range(len(EDGES)-1)])
def solve(Q,b,prior,lam):
    # convex nonnegative covariance regression, ridge to global prior
    Q=Q+lam*np.eye(len(b));b=b+lam*prior
    L=np.linalg.cholesky(Q);w=nnls(L.T,np.linalg.solve(L,b))[0];return w
def fit(tr,q,A,B,M,base):
    y=tr.discount.to_numpy();Y=(y[:,None]<=cal.CUT+1e-10).astype(float)
    sd=np.sqrt(np.maximum(M*(1-M),.045))
    Z=(Y-M)/sd;# cap rare improbable residuals
    Z=np.clip(Z,-4,4)
    widths=np.r_[np.diff(cal.CUT),2.];focus=np.mean(4*M*(1-M),axis=0);w=widths*focus;w=w/w.sum()
    z=Z*np.sqrt(w[None,:])
    reg=[];accQ=np.zeros((len(SCALES),len(SCALES)));accb=np.zeros(len(SCALES));tot=0
    for city in sorted(tr.city.unique()):
        i=np.flatnonzero(tr.city.eq(city));j=np.flatnonzero(q.city.eq(city));t=tr.iloc[i]
        d2,K=matrices(t,t,A[i],A[i]);Q,b,report=stats(K,d2,z[i],t)
        # Use sqrt of pair count, not treating all pair products as independent.
        n=np.sqrt(report['pairs']);accQ+=n*Q;accb+=n*b;tot+=n
        reg.append((city,i,j,K,Q,b,report))
    beta=solve(accQ/tot,accb/tot,np.zeros(len(SCALES)),.002)
    # scaled positive diagonal; no seller-level target effects.
    noise=float(np.mean(np.sum(z*z,axis=1)))
    cutbase=np.vstack([np.interp(cal.CUT,cal.GRID,row) for row in base])
    sdq=np.sqrt(np.maximum(cutbase*(1-cutbase),.045));delta=np.zeros((len(q),len(cal.CUT)));details={}
    for city,i,j,K,Q,b,report in reg:
        t=tr.iloc[i];v=q.iloc[j]
        local=solve(Q,b,beta,.02)
        # Bound signal variance to 60% of total residual variance.
        local*=min(1,.6*noise/max(local.sum(),1e-12))
        V=K@local
        weight=np.sqrt(t.seller_id.map(t.seller_id.value_counts()).to_numpy()).clip(1,3)
        V.flat[::len(i)+1]+=max(.4*noise,noise-local.sum())*weight+.02
        if len(j):
            _,Kq=matrices(v,t,B[j],A[i]);pred=(Kq@local)@cho_solve(cho_factor(V,check_finite=True),Z[i])
            delta[j]=pred*sdq[j]
        details[city]={**report,'weights':local.tolist()}
    return delta,dict(global_weights=beta.tolist(),noise=noise,city=details)
def job(f):
    it,iv,zi,zq,ext=cal.read_archive(f);d=core.d;tr,q=d.iloc[it],d.iloc[iv];assert not set(tr.seller_id)&set(q.seller_id);A,B=cal.contextual(tr,q,zi,zq)
    def get(path,key):
        with np.load(R/path) as z:
            assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv)
            return z[key].astype(float)
    M=get(f'p131_work/cdf_{f}.npz','meta');base=get(f'p116_work/cdf_{f}.npz','F');C=get(f'p106_work/group_cdf_{f}.npz','pool_control');old=get(f'p133_work/cdf_{f}.npz','regime_cdf')
    delta,rep=fit(tr,q,A,B,M,base);V=p.correct(base,delta)
    o=pd.read_csv(R/f'p133_work/group_{f}.csv');assert np.array_equal(o.idx,iv) and np.array_equal(o.id,q.id) and np.allclose(o.y,q.discount)
    models={'kriging':V,'kriging_pool':.5*(V+C),'kriging_p133_pool':.25*(V+old)+.5*C}
    for k,v in models.items():o[k]=cal.median(v)
    o.to_csv(D/f'group_{f}.csv',index=False);np.savez_compressed(D/f'cdf_{f}.npz',it=it,iv=iv,grid=cal.GRID,F=V.astype('float32'),delta=delta.astype('float32'))
    (D/f'fit_{f}.json').write_text(json.dumps(rep,indent=2))
    print(f,rep['global_weights'],rep['noise'],{k:float(abs(o.y-o[k]).mean()) for k in ['adaptive_regime_pool',*models]},flush=True)
if __name__=='__main__':
    fs=[int(x) for x in sys.argv[1:]] or [1,3]
    with ProcessPoolExecutor(max_workers=min(2,len(fs))) as ex:list(ex.map(job,fs))
