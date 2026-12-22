"""P103 graph varying coefficients and direct MAE loss.
Market statistics are target-free, optional transductive official covariates.
Unlike previous LAD, optimize weights proportional to relative action scale
for approximate MAE on the original target; compare the historical sqrt weight.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for p in ['p99_work','p100_work','p101_work','p102_work']:sys.path.insert(0,str(ROOT/p))
from structural import *
from calibrate_hedonic import get_hed,compact
from sklearn.decomposition import PCA
from residual import smooth_lad
from scipy.optimize import minimize

def design(tr,q,C,D,M,Mq,E,Eq,F,Fq,G,Gq,inter):
    im=SimpleImputer(strategy='median',keep_empty_features=True,add_indicator=False)
    A=im.fit_transform(np.c_[C[:,:37],M,E,F]);B=im.transform(np.c_[D[:,:37],Mq,Eq,Fq]);sc=StandardScaler().fit(A);A=np.clip(sc.transform(A),-4,4);B=np.clip(sc.transform(B),-4,4)
    im=SimpleImputer(strategy='median',keep_empty_features=True,add_indicator=False);a=im.fit_transform(G);b=im.transform(Gq);sc=StandardScaler().fit(a);a=np.clip(sc.transform(a),-4,4);b=np.clip(sc.transform(b),-4,4)
    # Price graph first 6 in each 25-column block, market ranks & support.
    ci=np.r_[*[np.arange(k*25,k*25+6) for k in range(4)],np.arange(100,112)]
    ci=ci[ci<a.shape[1]]
    # Use stable orthogonal factors for high-dimensional redundant stats.
    p=PCA(n_components=18,random_state=103).fit(a);u=p.transform(a)/np.maximum(p.explained_variance_**.5,.3);v=p.transform(b)/np.maximum(p.explained_variance_**.5,.3)
    def profiles(d):
        age=np.clip((2019-d.reg_year.to_numpy(float)-9)/7,-2,3);km=d.km.isna().to_numpy(float);dealer=d.seller_type.eq('dealer').to_numpy(float);firm=d.price_firm.to_numpy(float)
        return np.c_[dealer,firm,km,age,km*age,np.maximum(age,0),dealer*km,firm*dealer]
    z,zq=profiles(tr),profiles(q)
    def mat(A,a,u,z):
        k=a[:,ci]
        main=np.c_[np.ones(len(A)),A,.6*a,.85*u,.5*np.maximum(k,0),.5*np.minimum(k,0),.5*z]
        if inter:
            profile=z[:,[0,1,2,3,4]]
            # shrink interactions by design amplitude, keep shared main effects
            main=np.c_[main,.25*np.einsum('ij,ik->ijk',k,profile).reshape(len(k),-1),.35*np.einsum('ij,ik->ijk',u,profile).reshape(len(k),-1)]
        return main
    return mat(A,a,u,z),mat(B,b,v,zq)
def fit(tr,q,C,D,pr,pq,X,V,kind,lam,power,focus):
    y=tr.discount.to_numpy();s=np.maximum(1.,1+pr) if kind=='relative' else np.maximum(1.5,.5*(C[:,23]-C[:,17]))
    sq=np.maximum(1.,1+pq) if kind=='relative' else np.maximum(1.5,.5*(D[:,23]-D[:,17]))
    W=s**power
    if focus:W*=np.where((2019-tr.reg_year>=12)|tr.km.isna(),2.,1.)
    W=W/W.sum();target=(y-pr)/s;delta=.05;pen=np.ones(X.shape[1]);pen[0]=.07
    def obj(w):
        r=target-X@w;v=np.sqrt(r*r+delta**2)
        return W@v+lam*(pen@w**2),-X.T@(W*r/v)+2*lam*pen*w
    w=minimize(obj,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':250,'ftol':1e-10}).x
    return np.maximum(0,pq+sq*(V@w))
def run(job):
    s,f=job;t=time.time();d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv]
    H,Hq=get_hed(s,f,it,iv);E,Eq=compact(H,M),compact(Hq,Mq)
    z=np.load(ROOT/f'p100_work/pressure_features_{s}_{f}.npz');assert np.array_equal(z['it'],it);F,Fq=z['F'],z['Fq']
    z=np.load(ROOT/f'p101_work/anchorcal_ref_{s}_{f}.npz');assert np.array_equal(z['it'],it);pr=z['p100']
    z=np.load(ROOT/f'p103_work/graph_features_{s}_{f}.npz');assert np.array_equal(z['it'],it);G,Gq=z['G'],z['Gq']
    ref=pd.read_csv(ROOT/f'deliverables/P100/oof_{s}.csv').set_index('idx').loc[iv];assert np.array_equal(ref.id,q.id);pq=ref.P100.to_numpy()
    out={}
    for inter in [False,True]:
        X,V=design(tr,q,C,D,M,Mq,E,Eq,F,Fq,G,Gq,inter)
        for k,lam,power,focus in [('relative',.06,1.,False),('relative',.10,.5,False),('tail',.06,1.,False),('relative',.10,1.,True)]:
            out[f'vary{int(inter)}_{k}_{lam}_{power}_{int(focus)}']=fit(tr,q,C,D,pr,pq,X,V,k,lam,power,focus)
    res=pd.DataFrame(dict(idx=iv,fold=f,y=q.discount.to_numpy(),P100=pq,**out));res.to_csv(ROOT/f'p103_work/varying_inductive_{s}_{f}.csv',index=False)
    print(s,f,round(time.time()-t,1),sorted((abs(res.y-(.7*res.P100+.3*v)).mean(),k) for k,v in out.items())[:5],flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as ex:list(ex.map(run,[(s,f) for s in SEEDS for f in range(1,6)]))
