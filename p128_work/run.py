"""P128 local conditional realized net price distribution and matched control."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,importlib.util
R=Path(__file__).resolve().parents[1]
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
core=load('p114_core',R/'p114_work/run.py')
cal=load('p116_core',R/'p116_work/run.py')
market=load('p123_core',R/'p123_work/run.py')
import numpy as np,pandas as pd
from scipy.spatial.distance import cdist
from concurrent.futures import ProcessPoolExecutor
D=R/'p128_work';O=R/'deliverables/P128'
def calc(ref,q,y):
    A,C,G,S=market.pack(ref);B,E,H,T=market.pack(q)
    net=A[:,4]+np.log1p(-y/100)
    firm=ref.price_firm.to_numpy();dealer=ref.seller_type.eq('dealer').to_numpy()
    firmq=q.price_firm.to_numpy();dealerq=q.seller_type.eq('dealer').to_numpy()
    results=[];controls=[];stats=[]
    for lo in range(0,len(q),96):
        sl=slice(lo,min(lo+96,len(q)));u=B[sl];v=E[sl]
        da=(A[None,:,0]-u[:,None,0])/4.5;dk=(A[None,:,1]-u[:,None,1])/.95;de=(A[None,:,2]-u[:,None,2])/.7
        dp=(A[None,:,4]-u[:,None,4])/.35
        eq=[v[:,i,None]==C[None,:,i] for i in range(C.shape[1])]
        static=da**2+np.minimum(np.nan_to_num(de**2,nan=1),4)+np.where(np.isfinite(dk),np.minimum(dk**2,5),.6*(np.isfinite(A[None,:,1])!=np.isfinite(u[:,None,1])))+3.3*(~eq[0])+2.6*(~eq[1])+.7*(~eq[2])+.8*(~eq[3])+1.*(~eq[4])+.35*(~eq[5])+.7*(~eq[6])+.25*(~eq[7])
        static+=np.where(eq[6],np.minimum(cdist(H[sl],G,'sqeuclidean')/.0015,2),0)
        # Penalize other decision regimes rather than prohibit for sparse cells.
        dist=static+np.minimum(dp**2,6)+3.0*(firmq[sl,None]!=firm[None,:])+1.4*(dealerq[sl,None]!=dealer[None,:])
        dist=np.where(T[sl,None]==S[None,:],np.inf,dist)
        K=min(180,len(A));ix=np.argpartition(dist,K-1,axis=1)[:,:K];dd=np.take_along_axis(dist,ix,axis=1);w=np.exp(-np.maximum(dd-dd.min(1)[:,None],0)/1.45);w/=w.sum(1,keepdims=True)
        assert not np.any((T[sl,None]==S[ix])&(w>0))
        j=np.arange(len(u))[:,None]
        X=np.stack([np.ones_like(w),da[j,ix],np.nan_to_num(dk[j,ix]),np.nan_to_num(de[j,ix]),dp[j,ix]],axis=2)
        # slope prior one in natural log-price units (=.35 standardized).
        P=np.array([1e-7,.18,.20,.20,.22]);prior=np.array([0.,0.,0.,0.,.35])
        gram=np.einsum('nki,nk,nkj->nij',X,w,X)+np.diag(P)[None,:,:]
        rhs=np.einsum('nki,nk,nk->ni',X,w,net[ix])+P*prior
        beta=np.linalg.solve(gram,rhs[:,:,None])[:,:,0]
        adjusted=net[ix]-(X[:,:,1:]*beta[:,None,1:]).sum(2)
        disc=np.clip(100*(-np.expm1(adjusted-u[:,4,None])),0,45)
        # Restore legal gap at observed atom; no forced exact rounding elsewhere.
        disc=np.where(disc<.15,0,np.where(disc<=.3,.3,disc))
        F=np.sum(w[:,:,None]*(disc[:,:,None]<=cal.GRID[None,None,:]+1e-10),axis=1)
        C0=np.sum(w[:,:,None]*(y[ix,None]<=cal.GRID[None,None,:]+1e-10),axis=1)
        results.append(F);controls.append(C0);stats.append(np.c_[beta[:,4]/.35,1/(w*w).sum(1)])
    F=np.concatenate(results);C0=np.concatenate(controls);S=np.concatenate(stats)
    assert np.isfinite(F).all() and (np.diff(F,axis=1)>=-1e-10).all() and np.allclose(F[:,-1],1)
    return F,C0,S
def job(f):
    it,iv,zi,zq,ext=cal.read_archive(f);d=core.d;tr,q=d.iloc[it],d.iloc[iv];assert not set(tr.seller_id)&set(q.seller_id)
    F,C,S=calc(tr.drop(columns=['discount','id']),q.drop(columns=['discount','id']),tr.discount.to_numpy())
    with np.load(R/f'p106_work/group_cdf_{f}.npz') as z:
        assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv);P106=z['pool_control'].astype(float)
    with np.load(R/f'p116_work/cdf_{f}.npz') as z:
        assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv);P116=z['F'].astype(float)
    base=.5*(P106+P116)
    a=pd.read_csv(R/f'p116_work/group_{f}.csv');assert np.array_equal(a.idx,iv) and np.array_equal(a.id,q.id) and np.allclose(a.y,q.discount)
    assert np.max(abs(cal.median(base)-a.nonlinear_pool))<1e-4
    a['net_direct']=cal.median(F);a['raw_direct']=cal.median(C)
    a['net_pool']=cal.median(.75*base+.25*F);a['raw_pool']=cal.median(.75*base+.25*C)
    a['price_slope']=S[:,0];a['neff']=S[:,1]
    a.to_csv(D/f'group_{f}.csv',index=False);np.savez_compressed(D/f'cdf_{f}.npz',it=it,iv=iv,grid=cal.GRID,F=F.astype('float32'),Fraw=C.astype('float32'))
    print(f,{k:float(abs(a.y-a[k]).mean()) for k in ['nonlinear_pool','net_direct','raw_direct','net_pool','raw_pool']},flush=True)
    return a
if __name__=='__main__':
    fs=[int(x) for x in sys.argv[1:]] or [1,3]
    with ProcessPoolExecutor(max_workers=min(2,len(fs))) as ex:list(ex.map(job,fs))
