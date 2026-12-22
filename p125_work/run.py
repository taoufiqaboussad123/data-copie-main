"""Monotone hypernetwork for CDF calibration trained from scratch with NumPy."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,importlib.util
R=Path(__file__).resolve().parents[1]
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
core=load('p114_core',R/'p114_work/run.py')
cal=load('p116_core',R/'p116_work/run.py')
import numpy as np,pandas as pd
from scipy.special import logit,expit
from sklearn.preprocessing import StandardScaler
from concurrent.futures import ProcessPoolExecutor
D=R/'p125_work';O=R/'deliverables/P125'
def basis(F,cut):
    z=logit(np.clip(F,.0001,.9999));t=np.broadcast_to(np.log1p(cut)[None,:],z.shape)
    # Every basis column is increasing in the response threshold.
    return np.stack([z,*[np.logaddexp(0,z-k)-np.logaddexp(0,-k) for k in [-3.,-1.,1.,3.]],t,*[np.maximum(t-k,0) for k in [1.,2.,3.]]],axis=2)
def forward(params,A,H):
    W,b,V,c,U,d=params
    x=np.tanh(A@W+b);z=np.tanh(x@V+c);o=z@U+d
    slope=np.logaddexp(0,o[:,1:])
    L=o[:,0,None]+np.einsum('nkj,nj->nk',H,slope)
    return L,x,z,o
def objective_grad(params,A,H,Y,W):
    L,x,z,o=forward(params,A,H);p=expit(L)
    loss=np.mean(W*(np.logaddexp(0,L)-Y*L+.20*(p-Y)**2))
    dL=W*(p-Y+.40*(p-Y)*p*(1-p))/L.size
    go=np.c_[dL.sum(1),np.einsum('nk,nkj->nj',dL,H)*expit(o[:,1:])]
    w,b,v,c,u,d=params
    gz=(go@u.T)*(1-z*z);gx=(gz@v.T)*(1-x*x)
    grad=[A.T@gx,gx.sum(0),x.T@gz,gz.sum(0),z.T@go,go.sum(0)]
    for j in (0,2,4):
        loss+=.001*np.sum(params[j]**2)
        grad[j]+=.002*params[j]
    return float(loss),grad
def fit(A,B,F,G,y):
    H=basis(F,cal.CUT);J=basis(G,cal.GRID)
    Y=(y[:,None]<=cal.CUT[None,:]+1e-10).astype(float)
    W=np.r_[np.diff(cal.CUT),2.][None,:]*(.30+np.exp(-((F-.5)/.28)**2));W/=W.mean()
    r=np.random.default_rng(125);n=A.shape[0];p=A.shape[1];m=H.shape[2]
    target=np.r_[.82,np.full(m-1,.03)]
    params=[r.normal(0,.45/np.sqrt(p),(p,32)),np.zeros(32),r.normal(0,.45/np.sqrt(32),(32,16)),np.zeros(16),r.normal(0,.08,(16,m+1)),np.r_[0,np.log(np.expm1(target))]]
    # Numerical gradient verification before fitting, for both a matrix
    # weight and an output spline bias.
    L,g=objective_grad(params,A[:64],H[:64],Y[:64],W[:64])
    errs=[]
    for j,k in [(0,(0,0)),(4,(0,1)),(5,(3,))]:
        v=params[j][k];eps=1e-5;params[j][k]=v+eps;l1,_=objective_grad(params,A[:64],H[:64],Y[:64],W[:64]);params[j][k]=v-eps;l2,_=objective_grad(params,A[:64],H[:64],Y[:64],W[:64]);params[j][k]=v
        errs.append(abs((l1-l2)/(2*eps)-g[j][k]))
    assert max(errs)<1e-6
    mm=[np.zeros_like(v) for v in params];vv=[np.zeros_like(v) for v in params];step=0
    losses=[]
    for epoch in range(100):
        ix=r.permutation(n);lr=.003*(.30+.70*(1-epoch/100))
        for j in np.array_split(ix,max(1,int(np.ceil(n/256)))):
            _,grad=objective_grad(params,A[j],H[j],Y[j],W[j]);step+=1
            for k in range(len(params)):
                mm[k]=.9*mm[k]+.1*grad[k];vv[k]=.999*vv[k]+.001*grad[k]**2
                params[k]-=lr*(mm[k]/(1-.9**step))/(np.sqrt(vv[k]/(1-.999**step))+1e-8)
        if epoch in (0,24,49,74,99):losses.append(objective_grad(params,A,H,Y,W)[0])
    L,*_=forward(params,B,J);Q=expit(L);Q[:,-1]=1.
    assert np.isfinite(Q).all() and (np.diff(Q,axis=1)>=-1e-10).all()
    return Q,dict(gradient_error=max(errs),losses=losses)
def job(f):
    it,iv,zi,zq,ext=cal.read_archive(f);d=core.d;tr,q=d.iloc[it],d.iloc[iv];assert not set(tr.seller_id)&set(q.seller_id)
    A,B=cal.contextual(tr,q,zi,zq);y=tr.discount.to_numpy()
    v,u=cal.knots(zi,ext['levels']);F=cal.grid_fast(v,u,cal.CUT)
    A=A[:,1:];B=B[:,1:]
    Q0,diag=fit(A,B,F,ext['F_raw'],y)
    with np.load(R/f'p123_work/features_{f}.npz') as z:
        assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv);sc=StandardScaler().fit(z['A']);a=np.clip(sc.transform(z['A']),-4,4);b=np.clip(sc.transform(z['B']),-4,4)
    Q1,diag1=fit(np.c_[A,a],np.c_[B,b],F,ext['F_raw'],y)
    with np.load(R/f'p106_work/group_cdf_{f}.npz') as z:
        assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv);F106=z['pool_control'].astype(float)
    a=pd.read_csv(R/f'p116_work/group_{f}.csv');assert np.array_equal(a.idx,iv) and np.array_equal(a.id,q.id) and np.allclose(a.y,q.discount)
    a['neural']=cal.median(Q0);a['neural_market']=cal.median(Q1)
    a['neural_pool']=cal.median(.5*(Q0+F106));a['neural_market_pool']=cal.median(.5*(Q1+F106))
    a.to_csv(D/f'group_{f}.csv',index=False);np.savez_compressed(D/f'cdf_{f}.npz',it=it,iv=iv,grid=cal.GRID,F0=Q0.astype('float32'),F=Q1.astype('float32'))
    import json;(D/f'fit_{f}.json').write_text(json.dumps(dict(context=diag,market=diag1),indent=2))
    print(f,diag,diag1,{k:float(abs(a.y-a[k]).mean()) for k in ['nonlinear','nonlinear_pool','neural','neural_market','neural_pool','neural_market_pool']},flush=True)
    return a
if __name__=='__main__':
    fs=[int(x) for x in sys.argv[1:]] or [1,3]
    with ProcessPoolExecutor(max_workers=min(2,len(fs))) as ex:list(ex.map(job,fs))
