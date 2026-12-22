"""P102: regularized discontinuous spatial regime expert.
Reference-only oblique half-space and radial boundaries, shared CDF residual
boosting. Historical anchor is approximate and not fully nested; outer labels
used only to score. Avoid identifiers as features and n_messages entirely.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for x in ['p99_work','p100_work','p101_work']:sys.path.insert(0,str(ROOT/x))
from structural import *
from anchorcal import base_cdf,masks
from calibration import CUTS,GRID,median
from scipy import sparse
from scipy.special import expit
from concurrent.futures import ProcessPoolExecutor
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
def shapes(tr,q,profiles):
    """Candidate hard partitions, all geometry and cutpoints fitted on tr."""
    x=tr[['lat','lon']].to_numpy();v=q[['lat','lon']].to_numpy()
    c=tr.city.to_numpy();cq=q.city.to_numpy()
    a=[];b=[];names=[]
    fr=masks(tr);fq=masks(q)
    for city in sorted(set(c)):
        i=c==city;j=cq==city
        X=x[i];V=v[j]
        if len(X)<25:continue
        mu=X.mean(0);S=StandardScaler().fit(X);X=S.transform(X);V=S.transform(V)
        # Coordinates in comparable local units; all angles independent of y.
        u=[];w=[];labels=[]
        for theta in np.arange(16)*np.pi/16:
            d=np.array([np.cos(theta),np.sin(theta)])
            u.append(X@d);w.append(V@d);labels.append(f'angle{theta:.2f}')
        # centers on grid in standardized coordinate space.
        for cx,cy in [(0,0),(-1,0),(1,0),(0,-1),(0,1),(-.8,-.8),(-.8,.8),(.8,-.8),(.8,.8)]:
            u.append(((X-[cx,cy])**2).sum(1));w.append(((V-[cx,cy])**2).sum(1));labels.append(f'radius{cx},{cy}')
        for label,U,W in zip(labels,u,w):
            for t in np.unique(np.quantile(U,[.15,.30,.45,.60,.75,.9])):
                aa=np.zeros(len(tr),np.float32);bb=np.zeros(len(q),np.float32)
                aa[i]=(U<=t);bb[j]=(W<=t)
                # centered at city-level marginal to isolate geography, not city.
                cc=aa[i].mean()
                aa[i]-=cc;bb[j]-=cc
                for name,m,mq in [('all',np.ones(len(tr),bool),np.ones(len(q),bool))]+([(k,z,zq) for k,z,zq in zip(['firm','dealer','private_known','private_missing'],fr,fq)] if profiles else []):
                    if (i&m).sum()<30:continue
                    ag=aa*m;bg=bb*mq
                    if np.sum(ag*ag)<6:continue
                    a.append(ag);b.append(bg);names.append(f'{city}/{name}/{label}/{t:.3f}')
    return sparse.csc_matrix(np.array(a).T),sparse.csc_matrix(np.array(b).T),names

def calibrate(tr,q,C,D,pr,pq,mode):
    # Base CDF with the median P100 proxy aligned for reference and true
    # P100 predicted action for query, independent of their targets.
    A=base_cdf(C,pr,'atom');B=base_cdf(D,pq,'atom')
    ix=np.array([np.argmin(abs(GRID-v)) for v in CUTS]);O=A[:,ix];V=B
    y=tr.discount.to_numpy();Y=(y[:,None]<=CUTS).astype(float)
    H=np.column_stack([np.ones(len(CUTS)),np.log1p(CUTS)/2-1,CUTS==0,CUTS==.3])
    J=np.column_stack([np.ones(len(GRID)),np.log1p(GRID)/2-1,GRID==0,GRID==.3])
    wt=(.25+1.5*np.exp(-abs(O)*.8));wt[:,:2]*=1.5
    # Fit a modest global context correction with reference-only variables,
    # keeping the same calibration in all spatial variants.
    def prof(d,p):
        age=(2019-d.reg_year.to_numpy(float)-10)/8;lp=normalize(d)-11
        firm=d.price_firm.to_numpy(float);dealer=d.seller_type.eq('dealer').to_numpy(float);missing=d.km.isna().to_numpy(float)
        return np.c_[np.ones(len(d)),firm,dealer,missing,np.clip(age,-2,2),np.clip(lp,-3,3),firm*dealer,missing*dealer,np.log1p(p)/1.8]
    X=prof(tr,pr);Z=prof(q,pq);dim=X.shape[1]
    def objective(w):
        w=w.reshape(dim,4);eta=O+X@w@H.T;res=wt*(expit(eta)-Y)
        return np.mean(wt*(np.logaddexp(0,eta)-Y*eta))+.055*np.sum(w*w),((X.T@res@H)/Y.size+.11*w).ravel()
    w=minimize(objective,np.zeros(dim*4),jac=True,method='L-BFGS-B').x.reshape(dim,4)
    return O+X@w@H.T,V+Z@w@J.T,Y,wt,H,J

def fit(tr,q,C,D,pr,pq):
    O,V,Y,wt,H,J=calibrate(tr,q,C,D,pr,pq,0)
    out={'context_offset':median(np.maximum.accumulate(expit(V),axis=1))}
    diag={}
    for prof in [False,True]:
        a,b,names=shapes(tr,q,prof)
        # Full-batch multi-threshold Newton matching pursuit; coordinate-wise
        # group penalty discourages searching for highly local chance splits.
        for shrink,steps in [(14.,16),(35.,24)]:
            eta=O.copy();eq=V.copy();chosen=[]
            # regularized coefficients for threshold-specific direction
            sq=a.power(2);HH=H*H
            for k in range(steps):
                p=expit(eta);g=a.T@(wt*(Y-p)@H)
                h=sq.T@(wt*p*(1-p)@HH)+shrink*np.array([1.,2.,2.,2.])
                gain=np.sum(g*g/h,axis=1)
                # A 4-component approximated score; select a shared shape.
                j=int(gain.argmax());coef=np.clip(g[j]/h[j],-.8,.8)*.20
                u=a[:,j].toarray().ravel();v=b[:,j].toarray().ravel()
                eta+=u[:,None]*(H@coef)[None,:];eq+=v[:,None]*(J@coef)[None,:]
                chosen.append([names[j],float(gain[j])])
                if k+1 in [8,steps]:
                    label=f'boundary_{int(prof)}_{int(shrink)}_{k+1}'
                    out[label]=median(np.maximum.accumulate(expit(eq),axis=1));diag[label]=chosen.copy()
    return out,diag
def run(x):
    import json
    s,f=x;t=time.time();d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv]
    z=np.load(ROOT/f'p101_work/anchorcal_ref_{s}_{f}.npz');assert np.array_equal(z['it'],it)
    ref=pd.read_csv(ROOT/f'deliverables/P100/oof_{s}.csv').set_index('idx').loc[iv];assert np.array_equal(q.id,ref.id)
    out,diag=fit(tr,q,C,D,z['p100'],ref.P100.to_numpy())
    res=pd.DataFrame(dict(idx=iv,fold=f,y=q.discount.to_numpy(),P100=ref.P100.to_numpy(),**out));res.to_csv(ROOT/f'p102_work/boundary_{s}_{f}.csv',index=False)
    (ROOT/f'p102_work/boundary_{s}_{f}.json').write_text(json.dumps(diag,indent=2))
    print(s,f,round(time.time()-t,1),sorted((abs(res.y-v).mean(),k) for k,v in out.items())[:4],flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as ex:list(ex.map(run,[(s,f) for s in SEEDS for f in range(1,6)]))
