"""Vector Newton trees with a smooth CDF-logit adjustment per leaf."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,importlib.util,time,json
R=Path(__file__).resolve().parents[1];D=R/'p149_work'
def load(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
p=load('p116',R/'p116_work/run.py')
project=load('p147',R/'p147_work/run.py').project
import response_cal as cal
import numpy as np,pandas as pd
from scipy.special import expit,logit
from scipy.linalg import solve_banded
from sklearn.tree import DecisionTreeRegressor
from concurrent.futures import ProcessPoolExecutor
CUT=p.CUT[:-1]
def boost(A,B,F,G,y,lam):
    Y=(y[:,None]<=CUT[None,:]+1e-10).astype(float)
    # Average weights about 1, so regularization is in effective rows.
    W=np.diff(p.CUT)[None,:]*(.30+np.exp(-((F-.5)/.28)**2));W/=W.mean()
    L=logit(np.clip(F,.0001,.9999));Q=logit(np.clip(G,.0001,.9999));loss=[]
    # Smooth across positive thresholds; atoms are allowed different corrections.
    smooth=np.full(len(CUT)-1,lam);smooth[:2]*=.15
    lap=np.r_[0.,smooth]+np.r_[smooth,0.]
    for n in range(70):
        H=expit(L);g=W*(Y-H);h=W*np.maximum(H*(1-H),.015)
        # Joint split score: per-threshold standardized gradient,
        # normalizing by typical Hessian for rare vs common cuts.
        target=g/np.sqrt(np.maximum(h.mean(0),.01))[None,:]
        m=DecisionTreeRegressor(max_leaf_nodes=8,max_depth=4,min_samples_leaf=100,random_state=149+n).fit(A,target)
        leaf=m.apply(A);query=m.apply(B)
        for j in np.unique(leaf):
            i=leaf==j
            rhs=g[i].sum(0);di=h[i].sum(0)+8.+lap
            band=np.zeros((3,len(CUT)));band[0,1:]=-smooth;band[1]=di;band[2,:-1]=-smooth
            v=.10*np.clip(solve_banded((1,1),band,rhs),-1.5,1.5)
            L[i]+=v;Q[query==j]+=v
        if n in [0,9,29,69]:loss.append(float(np.sum(W*(np.logaddexp(0,L)-Y*L))/W.sum()))
    Z=project(np.c_[expit(Q),np.ones(len(B))],p.CUT)
    return np.vstack([np.interp(cal.GRID,p.CUT,row) for row in Z]),loss
def job(f):
    t0=time.time();it,iv,zi,zq,ext=cal.read_archive(f);d=pd.read_csv(R/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages');t,q=d.iloc[it],d.iloc[iv]
    assert not set(t.seller_id)&set(q.seller_id)
    A,B=cal.contextual(t,q,zi,zq)
    a,b,_=cal.calibrate(A,np.r_[A,B],ext['pit_left'],ext['pit_right'])
    err=float(max(np.max(abs(a[len(it):]-ext['a_context'])),np.max(abs(b[len(it):]-ext['b_context']))));assert err<.025
    # Query offsets exactly archived P110. Reference offsets fit only on reference.
    Fr=cal.grid_fast(*cal.knots(zi,ext['levels']),CUT);Fq=cal.grid_fast(*cal.knots(zq,ext['levels']),CUT)
    F=cal.apply(Fr,a[:len(it)],b[:len(it)]);G=cal.apply(Fq,ext['a_context'],ext['b_context'])
    # cal.apply may force last grid column to 1, explicitly reconstruct using raw logit
    F=expit(a[:len(it),None]+b[:len(it),None]*logit(np.clip(Fr,cal.EPS,1-cal.EPS)))
    G=expit(ext['a_context'][:,None]+ext['b_context'][:,None]*logit(np.clip(Fq,cal.EPS,1-cal.EPS)))
    def read(path,key):
        with np.load(R/path) as z:
            assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv)
            return z[key].astype(float)
    P116=read(f'p116_work/cdf_{f}.npz','F');P133=read(f'p133_work/cdf_{f}.npz','regime_cdf');C=read(f'p106_work/group_cdf_{f}.npz','pool_control')
    out=pd.read_csv(R/f'p133_work/group_{f}.csv');assert np.array_equal(out.idx,iv) and np.array_equal(out.id,q.id) and np.allclose(out.y,q.discount)
    cdf={};diag={'parity':err}
    # remove intercept column, input full contextual statistics and distribution shape.
    for name,lam in [('vector',0.),('smooth',12.)]:
        H,ls=boost(A[:,1:],B[:,1:],F,G,t.discount.to_numpy(),lam);diag[name]=ls
        T=project(np.clip(P133+H-P116,0,1),cal.GRID)
        for k,V in [(name+'_pool',.5*(H+C)),(name+'_transfer',.5*(T+C)),(name+'_half',.25*(P133+T)+.5*C)]:
            cdf[k]=V;out[k]=cal.median(V)
    out.to_csv(D/f'group_{f}.csv',index=False)
    np.savez_compressed(D/f'cdf_{f}.npz',it=it,iv=iv,grid=cal.GRID,**{k:v.astype('float32') for k,v in cdf.items()})
    diag['seconds']=time.time()-t0;(D/f'fit_{f}.json').write_text(json.dumps(diag,indent=2))
    print(f,diag,{k:float(abs(out.y-out[k]).mean()) for k in ['nonlinear_pool','adaptive_regime_pool',*cdf]},flush=True)
if __name__=='__main__':
    fs=[int(x) for x in sys.argv[1:]] or [1,3]
    with ProcessPoolExecutor(max_workers=min(2,len(fs))) as ex:list(ex.map(job,fs))
