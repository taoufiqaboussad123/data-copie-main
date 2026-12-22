"""Spatial correction of residual probabilities from 4000 cross-fitted reference cases.
Outer query labels never enter the field. P94/P95 is only a query-side anchor.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'deliverables/P95'));sys.path.insert(0,str(ROOT/'p95_work'))
from aligned import matrices_for
from p95_core import *
from scipy.special import expit,logit
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor,cho_solve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
CUT=np.array([0,.3,1,2,3,4,6,8,10,14,18,24,32,45])
def train(C,y,p):
    r=len(CUT)
    def x(a,p):
        c=np.tile(CUT,len(a));v=np.repeat(p,r)
        return np.column_stack([np.repeat(a,r,axis=0),c,np.log1p(c),(c-v)/5,np.log1p(c)-np.log1p(v)])
    m=HistGradientBoostingClassifier(max_iter=115,max_leaf_nodes=15,min_samples_leaf=85,
        l2_regularization=15,learning_rate=.06,monotonic_cst=[0]*C.shape[1]+[1]*4,random_state=96)
    m.fit(x(C,p),(y[:,None]<=CUT).ravel())
    def pred(C,p):return np.maximum.accumulate(m.predict_proba(x(C,p))[:,1].reshape(len(C),r),axis=1)
    return pred

def shift(C,p,pa):
    d=C.copy();d[:,:3]=np.maximum(0,d[:,:3]+(pa-p)[:,None]);return d

def fields(tr,q,rr,p,pq):
    xy=tr[['lat','lon']].to_numpy();xq=q[['lat','lon']].to_numpy()
    city=tr.city.to_numpy();cq=q.city.to_numpy();gr=tr.seller_id.to_numpy();gq=q.seller_id.to_numpy()
    priv=tr.seller_type.eq('private').to_numpy();privq=q.seller_type.eq('private').to_numpy()
    flex=tr.price_firm.eq(0).to_numpy();fq=q.price_firm.eq(0).to_numpy()
    miss=tr.km.isna().to_numpy(float);mq=q.km.isna().to_numpy(float)
    age=tr.reg_year.to_numpy();aq=q.reg_year.to_numpy()
    lp=np.log1p(p);lq=np.log1p(pq)
    out=np.zeros((len(q),3,rr.shape[1]))
    for c in np.unique(cq):
        b=np.flatnonzero(cq==c)
        for mode in [False,True]:
            a=np.flatnonzero((city==c)&(priv==mode))
            if not len(a):continue
            da=cdist(xy[a],xy[a]);db=cdist(xq[b],xy[a])
            same=gr[a][None,:]==gq[b,None]
            # Within-mode local field, share information across negotiability/mileage/age via additive kernel.
            # Private is unique; dealer uses seller-excluding weighted kernel, never a same-seller residual.
            if mode:
                assert not same.any()
                for k,scale in enumerate([.006,.014,.025]):
                    ca=.35+.65*np.exp(-np.abs(age[a,None]-age[a][None,:])/8.-1.2*np.abs(miss[a,None]-miss[a][None,:])
                        -1.0*np.abs(flex[a,None].astype(float)-flex[a][None,:].astype(float))-.7*np.abs(lp[a,None]-lp[a][None,:]))
                    cb=.35+.65*np.exp(-np.abs(aq[b,None]-age[a][None,:])/8.-1.2*np.abs(mq[b,None]-miss[a][None,:])
                        -1.0*np.abs(fq[b,None].astype(float)-flex[a][None,:].astype(float))-.7*np.abs(lq[b,None]-lp[a][None,:]))
                    Ka=np.exp(-.5*(da/scale)**2)*ca;Kb=np.exp(-.5*(db/scale)**2)*cb
                    mu=rr[a].mean(0);z=rr[a]-mu
                    pred=mu+Kb@cho_solve(cho_factor(Ka+np.eye(len(a))*3.),z)
                    w=np.where(privq[b],.85,.3)
                    out[b,k]+=pred*w[:,None]
            else:
                db[same]=np.inf;vv=~same
                prior=vv.astype(float)@rr[a]/np.maximum(vv.sum(1)[:,None],1)
                for k,scale in enumerate([.006,.014,.025]):
                    w=np.exp(-.5*(db/scale)**2)*(.35+.65*np.exp(-np.abs(aq[b,None]-age[a][None,:])/8.-1.2*np.abs(mq[b,None]-miss[a][None,:])-.7*np.abs(lq[b,None]-lp[a][None,:])))
                    val=(w@rr[a]+3*prior)/(w.sum(1)[:,None]+3)
                    wt=np.where(privq[b],.15,.7)
                    out[b,k]+=wt[:,None]*val
    return out

def pred(tr,q,C,y,p,D,pv,T4,p94):
    # Use only reference OOF surrogate features; no query true discount values.
    # Crossfit distributional residuals within references. P95 inner features can themselves share information
    # across reference subfolds, so this is an outer-only validation and NOT a fully independent inner test.
    Cf=C[:,:37];Df=D[:,:37];g=tr.seller_id.to_numpy();F=np.zeros((len(y),len(CUT)))
    for a,b in GroupKFold(4).split(y,groups=g):
        F[b]=train(Cf[a],y[a],p[a])(Cf[b],p[b])
    rr=(y[:,None]<=CUT)-F
    model=train(Cf,y,p);anchor=.5*(T4+p94)
    base=model(shift(Df,pv,anchor),anchor)
    G=fields(tr,q,rr,p,anchor);out={}
    def med(f):return median(np.array([np.interp(GRID,CUT,r) for r in np.maximum.accumulate(np.clip(f,0,1),axis=1)]))
    out['base']=med(base)
    for name,z in [('small',G[:,0]),('medium',G[:,1]),('large',G[:,2]),('pool',G.mean(1))]:
        for w in [.5,1.]:
            out[f'corr_{name}_{w}']=med(base+w*z)
    return out

def run(job):
    s,f=job;d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    t,iv,A,C,p,B,D,pv,y,T4=matrices_for(s,f,d)
    ref=pd.read_csv(ROOT/f'deliverables/P95/oof_{s}.csv').set_index('idx').loc[iv]
    out=pred(d.iloc[t],d.iloc[iv],C,y,p,D,pv,T4,ref.P94.to_numpy())
    yv=d.discount.iloc[iv].to_numpy()
    pd.DataFrame(dict(idx=iv,fold=f,y=yv,P95=ref.P95.to_numpy(),P94=ref.P94.to_numpy(),**out)).to_csv(ROOT/f'p96_work/field_{s}_{f}.csv',index=False)
    print(s,f,' '.join(f'{k}:{abs(yv-v).mean():.5f}'for k,v in out.items()),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as ex:list(ex.map(run,[(s,f) for s in (84471613,84471614) for f in range(1,6)]))
