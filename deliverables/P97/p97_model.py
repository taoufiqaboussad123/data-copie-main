"""P97 selected fixed spatial expert; functions copied from the executed experiment."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np,pandas as pd
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor,cho_solve
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from market_features import normalize
from calibration import CUTS
def raw(tr,q):
    def num(d):
        age=2019-d.reg_year.to_numpy(float);km=d.km.to_numpy(float);price=d.price_mad.to_numpy(float);lp=normalize(d)
        engine=np.where(d.engine_l>10,d.engine_l/1000,d.engine_l)
        v=d.version.fillna('').astype(str);opts=d[[c for c in d if c.startswith('opt_')]].to_numpy(float)
        p=np.exp(lp);x=[age,lp,np.log1p(km),np.log1p(km/np.maximum(age,1)),km==0,price<1000,d.km.isna(),
            engine,d.fiscal_power,d.seats,d.doors,d.price_firm,d.seller_type.eq('dealer'),d.first_owner,d.phone_verified,
            d.n_photos,np.log1p(d.desc_length),np.log1p(d.title_length),np.log1p(d.seller_n_ads),np.log1p(d.seller_since_months),
            d.post_month,d.ad_weekday,d.ad_hour,d.service_history.eq('oui'),d.service_history.eq('non'),v.str.len(),v.eq(''),
            pd.to_numeric(v.str.extract(r'(?i)(\d{2,3})\s*(?:bhp|hp|ch|cv)\b')[0],errors='coerce'),opts.sum(1)]
        for k in [100,500,1000,5000,10000]:x.extend([np.isclose(np.mod(p,k),0,atol=.001),np.abs(p/k-np.rint(p/k))])
        for k in [100,500,1000,5000,10000]:x.extend([np.where(np.isnan(km),0,np.isclose(np.mod(km,k),0)),np.abs(km/k-np.rint(km/k))])
        x.extend([v.str.contains('(?i)tdi|dci|bluehdi|turbo'),v.str.contains('(?i)sport|amg|premium|luxury'),v.str.contains('(?i)auto|dsg|tronic|pdk')])
        return np.column_stack([*x,opts])
    ca=tr[['make','model','body_type','gearbox','fuel','origin','city','color','service_history']].fillna('__NA__').astype(str).copy()
    cb=q[ca.columns].fillna('__NA__').astype(str).copy()
    ca['model']=ca.make+'|'+ca.model;cb['model']=cb.make+'|'+cb.model
    enc=OneHotEncoder(min_frequency=15,handle_unknown='ignore',sparse_output=False,dtype=np.float32)
    a=enc.fit_transform(ca);b=enc.transform(cb)
    # Coordinate differences within each city, not identification of seller or ID.
    xy=tr.groupby('city')[['lat','lon']].median()
    def coord(d):
        v=d[['lat','lon']].to_numpy()-xy.reindex(d.city).to_numpy()
        return v
    return np.column_stack([num(tr),coord(tr)]),np.column_stack([num(q),coord(q)]),a,b

def med(F):
    return np.array([0 if r[0]>=.5 else .3 if r[1]>=.5 else np.interp(.5,r[1:],CUTS[1:]) for r in F])

def std(a,b):
    m=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True);a=m.fit_transform(a);b=m.transform(b)
    sc=StandardScaler();return np.clip(sc.fit_transform(a),-3.5,3.5),np.clip(sc.transform(b),-3.5,3.5)

def kernels(X,V,tr,q,style):
    # Group-wise distances give each semantic block a comparable influence.
    C=X[:,:68];D=V[:,:68]
    groups=[([0,1,2,14,15]+list(range(16,23)),.25),([3,4,5,6,7,12],.27),
        (list(range(8,12))+list(range(23,37)),.19),(list(range(37,68)),.15),(list(range(68,X.shape[1])),.14)]
    a,b=std(X,V)
    aq=np.vstack([a,b]);n=len(X);N=len(aq)
    def kdist(ix):
        if not ix:return np.zeros((N,n),dtype=np.float32)
        ds=cdist(aq[:,ix],a[:,ix],'sqeuclidean').astype(np.float32)/len(ix)
        return ds
    dist=sum(w*kdist(ix) for ix,w in groups)
    # Multiple length scales, including additive group kernels.
    K=.42*np.exp(-dist/.7)+.30*np.exp(-dist/2.5)+.13*np.exp(-dist/.22)
    for ix,w in groups:
        K+=.15*w*np.exp(-kdist(ix)/.7)
    # Firm, dealer and missing mileage differences influence borrowing; no grouping by seller ID.
    reg=np.vstack([C[:,3:6],D[:,3:6]])
    diff=cdist(reg,reg[:n],'cityblock').astype(np.float32)
    R=np.exp(-diff*1.2)
    K*=.55+.45*R
    if style!='core':
        ra,rb,ca,cb=raw(tr,q);ra,rb=std(ra,rb);u=np.vstack([ra,rb])
        nraw=ra.shape[1]
        d=cdist(u,ra,'sqeuclidean').astype(np.float32)/nraw
        cats=np.vstack([ca,cb]);ds=cdist(cats,ca,'sqeuclidean').astype(np.float32)/9
        K=.67*K+.12*np.exp(-d/.5)*R+.09*np.exp(-ds/1.5)*np.exp(-dist/1.4)*(.5+.5*R)
        city=np.r_[tr.city.to_numpy(),q.city.to_numpy()]
        xy=np.vstack([tr[['lat','lon']].to_numpy(),q[['lat','lon']].to_numpy()])
        geo=cdist(xy,xy[:n],'sqeuclidean').astype(np.float32)
        geo=np.exp(-geo/(2*.008**2))*.4+np.exp(-geo/(2*.02**2))*.6
        geo*=city[:,None]==city[None,:n]
        K+=.12*geo*(.25+.75*R)*np.exp(-dist/1.5)
        if style=='geo':
            K=.7*K+.3*geo*(.2+.8*R)
    return K

def fitcdf(K,y,lam,conditional=False,weights=None):
    n=len(y);trK=K[:n];qK=K[n:];rr=np.ones(n) if weights is None else weights
    Z=(y[:,None]<=CUTS).astype(np.float64)
    def solve(i,z,l):
        ix=np.flatnonzero(i);base=np.average(z,axis=0,weights=rr[ix]);k=trK[np.ix_(ix,ix)].copy()
        k.flat[::len(ix)+1]+=l/rr[ix]
        return base+qK[:,ix]@cho_solve(cho_factor(k,lower=True,check_finite=False),z-base,check_finite=False)
    if not conditional: F=solve(np.ones(n,bool),Z,lam)
    else:
        low=solve(np.ones(n,bool),Z[:,:2],lam)
        low=np.maximum.accumulate(np.clip(low,0,1),axis=1)
        tail=y>.3
        ft=solve(tail,Z[tail,2:],lam)
        F=np.column_stack([low,low[:,1,None]+(1-low[:,1,None])*ft])
    return np.maximum.accumulate(np.clip(F,0,1),axis=1)

def route_fixed(tr,q,C,y,p,D,pv,T4,P96,M,Mq):
    X=np.column_stack([C,M]);V=np.column_stack([D,Mq])
    a=.5*(T4+P96)
    V[:,:3]=np.maximum(0,V[:,:3]+(a-pv)[:,None])
    K=kernels(X,V,tr,q,'geo')
    spatial=med(fitcdf(K,y,.8,conditional=False))
    use=q.seller_type.eq('private').to_numpy()&q.price_firm.eq(0).to_numpy()
    return np.where(use,.75*P96+.25*spatial,P96),spatial