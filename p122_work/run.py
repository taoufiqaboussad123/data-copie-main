"""P122 exploratory second-stage crossfit gate inside original group validation
folds. All CDF experts already fit entirely outside this outer fold. Gate
training and validation split by seller inside each outer fold. This is not
a deployment model: future gate requires genuinely nested CDFs on train.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,importlib.util
R=Path(__file__).resolve().parents[1]
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
core=load('p114_core',R/'p114_work/run.py')
cal=load('p116_core',R/'p116_work/run.py')
import numpy as np,pandas as pd
from scipy.special import expit,softmax
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from concurrent.futures import ProcessPoolExecutor
D=R/'p122_work';O=R/'deliverables/P122'
# Fixed prior includes P116 pool as primary anchor.
PRIOR=np.array([.65,.10,.10,.05,.05,.05])
NAMES=['P116_pool','P116','P119','P120','P106_hurdle','P106_param']
def fit(A,B,F,G,y,grid,conditional):
    # F: n x threshold x expert. Gate uses all rows on its own training
    # partition only; threshold sample weights are discount-unit intervals.
    if not conditional:A=np.ones((len(A),1));B=np.ones((len(B),1))
    n,k,e=F.shape;Z=(y[:,None]<=grid[None,:-1]+1e-10).astype(float)
    widths=np.diff(grid)[None,:]/n;prior=np.log(PRIOR)
    reg=np.full((A.shape[1],e),.08);reg[0]=.035
    def obj(x):
        beta=x.reshape(A.shape[1],e);W=softmax(A@beta+prior,axis=1)
        Q=np.einsum('nke,ne->nk',F,W)
        P=expit((Q-.5)/.055)
        # Smooth threshold disagreement approximates absolute error:
        # integrate wrong decision over target units; CRPS adds proper-score
        # stability and shrinkage to the fixed prior.
        L=Z*(1-P)+(1-Z)*P+.25*(Q-Z)**2
        d=widths*((1-2*Z)*P*(1-P)/.055+.5*(Q-Z))
        dw=np.einsum('nk,nke->ne',d,F)
        dz=W*(dw-(W*dw).sum(1,keepdims=True))
        return float(np.sum(widths*L)+np.sum(reg*beta**2)),(A.T@dz+2*reg*beta).ravel()
    r=minimize(obj,np.zeros(A.shape[1]*e),jac=True,method='L-BFGS-B',options={'maxiter':100,'ftol':1e-8})
    W=softmax(B@r.x.reshape(A.shape[1],e)+prior,axis=1)
    return np.einsum('nke,ne->nk',G,W),W,bool(r.success)
def job(f):
    D0=core.d
    with np.load(R/f'p106_work/group_cdf_{f}.npz') as z:
        it,iv,grid=z['it'],z['iv'],z['grid'];h=z['hurdle_control'].astype(float);p=z['censored_control'].astype(float);a=z['pool_control'].astype(float)
    fs=[]
    for stage in [116,119,120]:
        with np.load(R/f'p{stage}_work/cdf_{f}.npz') as z:
            assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv) and np.array_equal(z['grid'],grid);fs.append(z['F'].astype(float))
    base=.5*(a+fs[0])
    F=np.stack([base,*fs,h,p],axis=2)
    assert np.isfinite(F).all() and (np.diff(F,axis=1)>=-1e-7).all()
    q=D0.iloc[iv];assert not set(q.seller_id)&set(D0.iloc[it].seller_id)
    y=q.discount.to_numpy();price=q.price_mad.to_numpy(float);price=np.log1p(np.where(price<1000,1000*price,price));km=q.km.to_numpy(float)
    med=np.column_stack([cal.median(F[:,:,j]) for j in range(F.shape[2])])
    raw=np.c_[q.price_firm,q.seller_type.eq('dealer'),np.isnan(km),2019-q.reg_year,price,np.log1p(km),F[:,0,0],F[:,1,0],med[:,0],med[:,1:]-med[:,0,None]]
    # Training grid every second point, includes atoms and endpoint.
    idx=np.unique(np.r_[0,1,np.arange(2,len(grid),2),len(grid)-1])
    reduced=F[:,idx[:-1],:]
    wf=np.zeros((len(q),len(NAMES)));wc=wf.copy();ff=np.zeros_like(base);fc=ff.copy();seen=np.zeros(len(q),bool);meta=[]
    for j,(a,b) in enumerate(GroupKFold(5,shuffle=True,random_state=122).split(q,groups=q.seller_id),1):
        assert not set(q.iloc[a].seller_id)&set(q.iloc[b].seller_id) and not seen[b].any();seen[b]=True
        imp=SimpleImputer(strategy='median',keep_empty_features=True);x=imp.fit_transform(raw[a]);z=imp.transform(raw[b]);sc=StandardScaler().fit(x)
        X=np.c_[np.ones(len(x)),np.clip(sc.transform(x),-3,3)];B=np.c_[np.ones(len(z)),np.clip(sc.transform(z),-3,3)]
        ff[b],wf[b],s1=fit(X,B,reduced[a],F[b],y[a],grid[idx],True)
        fc[b],wc[b],s2=fit(X,B,reduced[a],F[b],y[a],grid[idx],False)
        meta.append((j,s1,s2));print(f,j,s1,s2,flush=True)
    assert seen.all() and (np.diff(ff,axis=1)>=-1e-7).all()
    z=pd.read_csv(R/f'p116_work/group_{f}.csv');assert np.array_equal(z.idx,iv) and np.allclose(z.y,y)
    assert np.max(abs(cal.median(base)-z.nonlinear_pool))<1e-4
    z['conditional_gate']=cal.median(ff);z['constant_gate']=cal.median(fc)
    for k,c in enumerate(NAMES):z['w_'+c]=wf[:,k]
    z.to_csv(D/f'group_{f}.csv',index=False)
    np.savez_compressed(D/f'cdf_{f}.npz',it=it,iv=iv,grid=grid,F=ff.astype('float32'),F_constant=fc.astype('float32'))
    print(f,{k:float(abs(z.y-z[k]).mean()) for k in ['nonlinear_pool','conditional_gate','constant_gate']},flush=True)
    return z
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as ex:o=pd.concat(list(ex.map(job,[1,3])),ignore_index=True)
    o.to_csv(O/'P122_OOF.csv',index=False);rows=[]
    for scope,z in [('pooled',o),*list(o.groupby('fold'))]:
        for k in ['conditional_gate','constant_gate']:
            c='nonlinear_pool';g=abs(z.y-z[c])-abs(z.y-z[k]);lo,hi=core.ci(z,g)
            rows.append(dict(scope=scope,model=k,control=c,n=len(z),mae=abs(z.y-z[k]).mean(),control_mae=abs(z.y-z[c]).mean(),gain=g.mean(),ci_lo=lo,ci_hi=hi))
    a=pd.DataFrame(rows);a.to_csv(O/'P122_RESULTS.csv',index=False);print(a.to_string(index=False),flush=True)
