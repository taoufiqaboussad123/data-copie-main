"""P99: independently fit gate and positive tail, with learned nonstationary spatial basis.
All supervised reference arrays for query outer fold are frozen. No ids or n_messages.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
for path in ['p98_work','p97_work','deliverables/P96']:sys.path.insert(0,str(ROOT/path))
import numpy as np,pandas as pd
from scipy.special import expit,logit,ndtr,ndtri
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler,OneHotEncoder,SplineTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score,log_loss
from concurrent.futures import ProcessPoolExecutor
from neural import cached_arrays
from calibrate_transfer import get_transfer
from calibrate_geo import get_geo
from calibration import GRID,median
from market_features import normalize
SEEDS=[84471613,84471614]

def raw_design(tr,q):
    def raw(d):
        age=2019-d.reg_year.to_numpy(float);km=d.km.to_numpy(float);p=normalize(d);v=d.version.fillna('')
        e=np.where(d.engine_l>10,d.engine_l/1000,d.engine_l); opt=d[[c for c in d if c.startswith('opt_')]].to_numpy(float)
        vals=[age,km/100000.,np.log1p(km)/10,np.log1p(km/np.maximum(age,1))/10,p,p-10.8,
              d.km.isna(),d.price_firm,d.seller_type.eq('dealer'),d.n_photos,d.service_history.eq('oui'),d.service_history.eq('non'),
              np.log1p(d.desc_length),d.title_length,d.first_owner,d.phone_verified,d.seller_since_months,
              np.log1p(d.seller_n_ads),e,d.fiscal_power,d.seats,d.doors,d.post_month,d.ad_hour,d.ad_weekday,
              d.price_mad<1000, v.str.len(),opt.sum(1)]
        for c in ['version','color','seats','doors','body_type','service_history']: vals.append(d[c].isna())
        return np.column_stack([*vals,opt])
    a,b=raw(tr),raw(q)
    cats=['city','make','model','body_type','fuel','gearbox','origin','color','service_history']
    o=OneHotEncoder(min_frequency=15,handle_unknown='ignore',sparse_output=False)
    ca=o.fit_transform(tr[cats].fillna('NA').astype(str));cb=o.transform(q[cats].fillna('NA').astype(str))
    return a,b,ca,cb

def geo_basis(tr,q):
    # Explicit radial coordinates, directional drift, periodic basis and shared
    # multiscale ellipses. Standardization is computed from positional references.
    ct=tr.city.to_numpy();cq=q.city.to_numpy()
    xy=tr[['lat','lon']].to_numpy(float);xq=q[['lat','lon']].to_numpy(float)
    a=np.zeros_like(xy);b=np.zeros_like(xq)
    U=[];V=[]
    for c in sorted(set(ct)):
        i=ct==c;j=cq==c;mu=xy[i].mean(0);cov=np.cov(xy[i].T)+np.eye(2)*1e-8;L=np.linalg.cholesky(cov)
        a[i]=np.linalg.solve(L,(xy[i]-mu).T).T;b[j]=np.linalg.solve(L,(xq[j]-mu).T).T
        u=a[i];v=b[j];centers=np.array([(x,y) for x in [-1.5,-.75,0,.75,1.5] for y in [-1.5,-.75,0,.75,1.5]])
        def bas(t):
            r=(t*t).sum(1);res=[t[:,0],t[:,1],t[:,0]*t[:,1],t[:,0]**2,t[:,1]**2,r,np.exp(-r/2)]
            for width in [.35,.7,1.4]:
                res.extend(np.exp(-cdist(t,centers,'sqeuclidean')/(2*width**2)).T)
            for f in [1.,2.,4.]:
                for v0 in [t[:,0],t[:,1],(t[:,0]+t[:,1])/np.sqrt(2),(t[:,0]-t[:,1])/np.sqrt(2)]:
                    res.extend([np.sin(f*v0),np.cos(f*v0)])
            return np.column_stack(res)
        z=bas(u);w=bas(v);A=np.zeros((len(tr),z.shape[1]));B=np.zeros((len(q),z.shape[1]));A[i]=z;B[j]=w;U.append(A);V.append(B)
    # raw geographic harmonics in common degree-space: tests a shared hidden field
    def glo(t):
        r=(t*t).sum(1)
        return np.column_stack([t,r,np.exp(-r/2),np.exp(-r/0.5)])
    return np.column_stack(U),np.column_stack(V),glo(a),glo(b),a,b

def design(tr,q,C,D,M,Mq,N,Nq,G,Gq,mode):
    a,b,ca,cb=raw_design(tr,q);g,h,ag,bg,xy,xq=geo_basis(tr,q)
    sel=np.r_[np.arange(11),np.arange(11,N.shape[1],6),np.arange(12,N.shape[1],6),np.arange(13,N.shape[1],6)]
    if mode=='raw':A=np.c_[a,ag];B=np.c_[b,bg]
    elif mode=='rich':A=np.c_[a,ag,C[:,:37],M,N[:,sel],G];B=np.c_[b,bg,D[:,:37],Mq,Nq[:,sel],Gq]
    else:A=np.c_[a,ag,C[:,:37],M];B=np.c_[b,bg,D[:,:37],Mq]
    im=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)
    z=im.fit_transform(A);w=im.transform(B);ss=StandardScaler().fit(z);z=np.clip(ss.transform(z),-4,4);w=np.clip(ss.transform(w),-4,4)
    # shared smooth transformations, age/mileage/price, missingness and group interactions
    core=np.r_[0:17,18:22];t=z[:,core];v=w[:,core]
    # interaction between age, mileage, and price, compact basis
    pairs=[(0,1),(0,2),(0,4),(1,4),(0,6),(4,6),(0,7),(0,8),(4,7),(4,8),(7,8),(7,9),(8,9),(7,10),(8,10),(9,10),(6,8)]
    def extra(s,r):
        return np.column_stack([.65*np.maximum(s,0),.55*np.maximum(-s,0),*[r[:,i]*r[:,j]*.6 for i,j in pairs]])
    # spatial features scaled and moderated across seller groups; center and radial features exist above.
    pa=(tr.seller_type.eq('private')&tr.price_firm.eq(0)).to_numpy(float)
    pb=(q.seller_type.eq('private')&q.price_firm.eq(0)).to_numpy(float)
    X=np.c_[z,ca*.8,extra(t,z),g*.6,g*pa[:,None]*.7]
    V=np.c_[w,cb*.8,extra(v,w),h*.6,h*pb[:,None]*.7]
    return X,V,np.c_[A,ca,xy],np.c_[B,cb,xq],xy,xq

def gate(X,V,A,B,y,mode):
    if mode.startswith('log'):
        C=float(mode.split('_')[1]);pred=[]
        for t in [y==0,y<=.3]:
            m=LogisticRegression(C=C,max_iter=300,solver='lbfgs').fit(X,t);pred.append(m.predict_proba(V)[:,1])
    else:
        pred=[]
        for t in [y==0,y<=.3]:
            m=HistGradientBoostingClassifier(max_iter=180,max_leaf_nodes=15,min_samples_leaf=22,l2_regularization=7,learning_rate=.055,random_state=99).fit(A,t)
            pred.append(m.predict_proba(B)[:,1])
    return pred[0],np.maximum(pred[0],pred[1])

def positive_design(X,V):
    # omit city-specific spectral features in tail: high-variance when only 2671 positive.
    # keep the raw standardized, category, spline and pairwise bases; trim all long city bases.
    n_sp=2*10*(7+75+24)
    x=X[:,:-n_sp];v=V[:,:-n_sp]
    return np.c_[np.ones(len(x)),x],np.c_[np.ones(len(v)),v]
def tail_glm(X,V,raw,rawq,y,kind,lam):
    # Heteroskedastic shifted nonlinear location-scale regression.
    X,V=positive_design(X,V)
    i=y>.3;A=X[i];z=y[i]-.3
    # tail offsets and scale are learned separately, allowing severity uncertainty.
    if kind=='asinh':t=np.arcsinh(z/4);grid=np.arcsinh((GRID[2:]-.3)/4)
    elif kind=='sqrt':t=np.sqrt(z);grid=np.sqrt(GRID[2:]-.3)
    elif kind=='log':t=np.log(z);grid=np.log(GRID[2:]-.3)
    else:t=z/5;grid=(GRID[2:]-.3)/5
    H=np.c_[np.ones(len(X)),X[:,[1,2,3,5,7,8,9,10,11,12,13]]]
    J=np.c_[np.ones(len(V)),V[:,[1,2,3,5,7,8,9,10,11,12,13]]]
    h=H[i];n=A.shape[1];p=np.ones(n);p[0]=.005;g=np.ones(h.shape[1]);g[0]=.01
    def objective(w):
        mu=A@w[:n];l=h@w[n:];sigma=np.exp(np.clip(l,-2.5,2.5));r=(t-mu)/sigma
        # robust Student-like likelihood (df = 5) protects locations from tail extremes
        loss=np.log(sigma)+3*np.log1p(r*r/5)
        dmu=-6*r/(5+r*r)/sigma
        ds=(1-6*r*r/(5+r*r))*((l>-2.5)&(l<2.5))
        return loss.mean()+lam*(p@w[:n]**2)+.08*(g@w[n:]**2),np.r_[A.T@dmu/len(t)+2*lam*p*w[:n],h.T@ds/len(t)+.16*g*w[n:]]
    w0=np.zeros(n+h.shape[1]);w0[0]=np.median(t);w0[n]=np.log(max(.2,np.std(t)))
    opt=minimize(objective,w0,jac=True,method='L-BFGS-B',options={'maxiter':350,'ftol':1e-10})
    mu=V@opt.x[:n];sd=np.exp(np.clip(J@opt.x[n:],-2.5,2.5))
    from scipy.special import stdtr
    # Re-normalize positive truncation for transforms with finite lower boundary.
    f=stdtr(5,(grid[None,:]-mu[:,None])/sd[:,None]);l=stdtr(5,-mu/sd) if kind!='log' else np.zeros(len(V))
    return np.clip((f-l[:,None])/np.maximum(1-l[:,None],1e-6),0,1)

def tail_quant(A,B,y):
    i=y>.3;tar=y[i];QQ=np.array([.04,.10,.20,.30,.40,.50,.60,.70,.80,.90,.96]);pred=[]
    for q in QQ:
        model=HistGradientBoostingRegressor(loss='quantile',quantile=q,max_iter=120,max_leaf_nodes=11,min_samples_leaf=25,l2_regularization=9,learning_rate=.055,random_state=99).fit(A[i],tar)
        pred.append(model.predict(B))
    v=np.maximum.accumulate(np.column_stack(pred),axis=1)
    return np.array([np.interp(GRID[2:],np.r_[.3,z,max(45,z[-1]+.1)],np.r_[0,QQ,1]) for z in v])

def combine(p0,low,F):
    return median(np.column_stack([p0,low,low[:,None]+(1-low[:,None])*F]))

def run(job):
    s,f=job;d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv]
    N,Nq,_,_=get_transfer(s,f,it,iv);G,Gq=get_geo(s,f,it,iv)
    r=pd.read_csv(ROOT/f'deliverables/P98/oof_{s}.csv').set_index('idx').loc[iv];assert r.id.equals(pd.Series(q.id.to_numpy(),index=iv,name='id'))
    y=tr.discount.to_numpy();yy=q.discount.to_numpy();out={};heads={};tails={}
    for name in ['raw','core','rich']:
        X,V,A,B,xy,xq=design(tr,q,C,D,M,Mq,N,Nq,G,Gq,name)
        for g in ['log_0.03','log_0.12','log_0.5','hgb']:
            z,l=gate(X,V,A,B,y,g);heads[name+'_'+g]=(z,l)
        # tail experts designed explicitly on positive values, no zero contamination.
        for kind in ['asinh','sqrt','log','raw']:
            tails[name+'_'+kind]=tail_glm(X,V,A,B,y,kind,.045)
        if name!='raw':tails[name+'_q']=tail_quant(A,B,y)
    for g,(z,l) in heads.items():
        out['low_'+g]=l;out['zero_'+g]=z
        for k,F in tails.items():
            if k.split('_')[0]==g.split('_')[0] or k in ['rich_asinh','rich_q']:
                out[g+'__'+k]=combine(z,l,F)
    # pooled probability gate plus different positive tail forms; no query target in fitting.
    for w in [.25,.50,.75]:
        z,l=heads['rich_log_0.12'];zz,ll=heads['rich_hgb'];zp=w*z+(1-w)*zz;lp=w*l+(1-w)*ll
        for k,F in tails.items():out[f'gatepool_{w}__{k}']=combine(zp,lp,F)
    for k,F in tails.items():
        out['oracle_tail_'+k]=np.array([np.interp(.5,r,GRID[2:]) for r in F])
    o=pd.DataFrame(dict(idx=iv,fold=f,y=yy,P98=r.P98.to_numpy(),**out))
    o.to_csv(ROOT/f'p99_work/struct_{s}_{f}.csv',index=False)
    print(s,f,'P98',abs(yy-r.P98).mean(),'best',sorted((abs(yy-(.75*r.P98+.25*v)).mean(),k) for k,v in out.items() if '__' in k)[:3],flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=5) as ex:list(ex.map(run,[(s,f) for s in SEEDS for f in range(1,6)]))
