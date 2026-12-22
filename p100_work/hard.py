"""Specialist expert for age >= 12 or missing odometer. Partial pooling and
direct residual correction fit only on outer references. No label-based routing.
"""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'p99_work'))
from structural import *
from calibrate_hedonic import get_hed,compact
from residual import proxies,ordinal,smooth_lad
from tobit import matrix
from scipy.optimize import minimize
from scipy.special import log_ndtr

def hardmask(t):
    return ((2019-t.reg_year>=12)|t.km.isna()).to_numpy()
def local_lad(A,B,C,D,y,p,pq,tr,q,mode,scale_kind):
    from residual import scale
    im=SimpleImputer(strategy='median',keep_empty_features=True);U=im.fit_transform(np.c_[A,p]);V=im.transform(np.c_[B,pq]);ss=StandardScaler().fit(U);U=np.clip(ss.transform(U),-4,4);V=np.clip(ss.transform(V),-4,4)
    i=hardmask(tr);mi=tr.km.isna().to_numpy(float);mq=q.km.isna().to_numpy(float)
    def des(U,m):
        return np.c_[np.ones(len(U)),U, .65*np.maximum(U[:,:20],0), .55*U[:,:25]*m[:,None]]
    X,W=des(U,mi),des(V,mq)
    s=scale(C,p,scale_kind);sq=scale(D,pq,scale_kind);z=(y-p)/s
    # shrink overall correction and borrow easy rows with reduced weight
    wt=np.where(i,1.,mode)*np.sqrt(s);wt/=wt.sum()
    reg=np.ones(X.shape[1]);reg[0]=.05
    def obj(w):
        e=z-X@w;h=np.sqrt(e*e+.075**2)
        return wt@h+.065*(reg@w**2),-X.T@(wt*e/h)+.13*reg*w
    fit=minimize(obj,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':300,'ftol':1e-10})
    return np.maximum(0,pq+sq*(W@fit.x))

def weighted_quantile(A,B,C,D,y,p,pq,tr,q,mode):
    # direct residual quantile, not point regression on global Y
    from residual import scale
    s=scale(C,p,'tail');sq=scale(D,pq,'tail');z=(y-p)/s
    i=hardmask(tr);w=np.where(i,1.,mode)*s;w/=w.mean()
    o=HistGradientBoostingRegressor(loss='quantile',quantile=.5,max_iter=125,max_leaf_nodes=9,min_samples_leaf=35,l2_regularization=10,learning_rate=.055,random_state=100)
    o.fit(np.c_[A,p,s],z,sample_weight=w)
    return np.maximum(0,pq+sq*o.predict(np.c_[B,pq,sq]))
def experts(tr,q,C,p,D,pv,M,Mq,N,Nq,G,Gq,H,Hq,F,Fq,P99,r):
    y=tr.discount.to_numpy();E,Eq=compact(H,M),compact(Hq,Mq)
    j=np.r_[np.arange(11),np.arange(11,N.shape[1],6),np.arange(12,N.shape[1],6),np.arange(13,N.shape[1],6)]
    pr=proxies(r,tr,p)['proxy'];out={}
    for name,A,B in [('compact',np.c_[C[:,:37],M,E,F],np.c_[D[:,:37],Mq,Eq,Fq]),('rich',np.c_[C,M,N[:,j],G,E,F],np.c_[D,Mq,Nq[:,j],Gq,Eq,Fq])]:
        for ww in [0.,.2,.5]:
            for sc in ['relative','tail']:
                out[f'{name}_lad_{ww}_{sc}']=local_lad(A,B,C,D,y,pr,P99,tr,q,ww,sc)
            out[f'{name}_quant_{ww}']=weighted_quantile(A,B,C,D,y,pr,P99,tr,q,ww)
    # dedicated threshold model learned only from the hard population
    i=hardmask(tr);A=np.c_[C[:,:37],M,E,N[:,j],F];B=np.c_[D[:,:37],Mq,Eq,Nq[:,j],Fq]
    for sc in ['relative','tail']:
        out['hard_ord_'+sc]=ordinal(A[i],y[i],pr[i],B,P99,sc,1.)
    return out
def run(job):
    import time
    s,f=job;t=time.time();d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages');it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv]
    N,Nq,_,_=get_transfer(s,f,it,iv);G,Gq=get_geo(s,f,it,iv);H,Hq=get_hed(s,f,it,iv)
    z=np.load(ROOT/f'p100_work/pressure_features_{s}_{f}.npz');assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv);F,Fq=z['F'],z['Fq']
    z=np.load(ROOT/f'p97_work/refpred_v2_calibrated_{s}_{f}.npz');assert np.array_equal(z['idx'],it);r={k:z[k] for k in z.files if k!='idx'}
    ref=pd.read_csv(ROOT/f'deliverables/P99/oof_{s}.csv').set_index('idx').loc[iv];assert np.array_equal(q.id,ref.id)
    out=experts(tr,q,C,p,D,pv,M,Mq,N,Nq,G,Gq,H,Hq,F,Fq,ref.P99.to_numpy(),r)
    a=pd.DataFrame(dict(idx=iv,fold=f,y=q.discount.to_numpy(),P99=ref.P99.to_numpy(),**out))
    a.to_csv(ROOT/f'p100_work/hard_{s}_{f}.csv',index=False)
    print(s,f,round(time.time()-t,1),sorted((abs(a.y-(a.P99+.3*hardmask(q)*(v-a.P99))).mean(),k) for k,v in out.items())[:5],flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=5) as ex:list(ex.map(run,[(s,f) for s in SEEDS for f in range(1,6)]))
