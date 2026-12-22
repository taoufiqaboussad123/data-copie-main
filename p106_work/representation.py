"""P106 multi-view masked covariate reconstruction. No discount, row id,
seller identity, or n_messages used. Reference-only vocabulary and scaling.
A low-rank neural denoiser learns dependencies between whole feature groups,
not the target. Its conditional predictions, anomalies, and embedding are
features for a subsequent separate supervised model."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np,pandas as pd
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from scipy.special import expit

def views(ref,q):
    def cols(d):
        km=d.km.to_numpy(float);price=d.price_mad.to_numpy(float);p=np.where(price<1000,price*1000,price);age=2019-d.reg_year.to_numpy(float)
        eng=np.where(d.engine_l>10,d.engine_l/1000,d.engine_l)
        v=d.version.fillna('').astype(str)
        opts=d.filter(regex='^opt_').to_numpy(float)
        num=[
          np.c_[age,eng,d.fiscal_power,d.seats,d.doors,v.str.len(),v.eq(''),pd.to_numeric(v.str.extract(r'(?i)(\d{2,3})\s*(?:bhp|hp|ch|cv)\b')[0],errors='coerce')],
          np.c_[np.log(np.maximum(1,p)),np.log1p(km),np.log1p(km/np.maximum(age,1)),np.isnan(km),price<1000,d.price_firm],
          np.c_[opts,opts.sum(1),d.first_owner],
          np.c_[d.lat,d.lon,d.post_month,np.sin(2*np.pi*d.ad_hour/24),np.cos(2*np.pi*d.ad_hour/24),np.sin(2*np.pi*d.ad_weekday/7),np.cos(2*np.pi*d.ad_weekday/7)],
          np.c_[d.n_photos,np.log1p(d.desc_length),d.title_length,np.log1p(d.seller_n_ads),np.log1p(d.seller_since_months),d.phone_verified,d.seller_type.eq('dealer')],
          np.c_[d.service_history.isna(),d.service_history.eq('oui'),d.color.isna(),d.body_type.isna(),d.seats.isna(),d.doors.isna()]]
        cats=[['make','model','fuel','gearbox','body_type'],[],[],['city'],['seller_type'],['service_history','origin','color']]
        return num,cats
    a,cat=cols(ref);b,_=cols(q);out=[];oq=[];groups=[]
    for j,(x,z,cc) in enumerate(zip(a,b,cat)):
        im=SimpleImputer(strategy='median',keep_empty_features=True,add_indicator=True)
        x=im.fit_transform(x);z=im.transform(z);sc=StandardScaler().fit(x)
        x=np.clip(sc.transform(x),-4,4);z=np.clip(sc.transform(z),-4,4)
        if cc:
            enc=OneHotEncoder(min_frequency=20,handle_unknown='ignore',sparse_output=False,dtype='float32')
            c=enc.fit_transform(ref[cc].fillna('NA').astype(str));cq=enc.transform(q[cc].fillna('NA').astype(str))
            # No rare category dominates reconstruction objective.
            m=c.mean(0);std=np.maximum(.24,np.sqrt(m*(1-m)))
            x=np.c_[x,(c-m)/std];z=np.c_[z,(cq-m)/std]
        out.append(x);oq.append(z);groups.extend([j]*x.shape[1])
    return np.column_stack(out).astype('float32'),np.column_stack(oq).astype('float32'),np.array(groups)

def train(A,G,seed=106,epochs=85,width=48):
    rng=np.random.default_rng(seed);n,d=A.shape;k=int(G.max())+1
    params=[rng.normal(0,1/np.sqrt(d+k),(d+k,width)).astype('float32'),np.zeros(width,'float32'),
            rng.normal(0,1/np.sqrt(width),(width,width)).astype('float32'),np.zeros(width,'float32'),
            rng.normal(0,.3/np.sqrt(width),(width,d)).astype('float32'),np.zeros(d,'float32')]
    m=[np.zeros_like(w) for w in params];v=[np.zeros_like(w) for w in params];step=0
    gw=(1/np.sqrt(np.bincount(G)))[G].astype('float32');gw/=gw.mean()
    for ep in range(epochs):
        for ii in np.array_split(rng.permutation(n),int(np.ceil(n/192))):
            x=A[ii]
            # Mask all of one view, sometimes a second one; never condition on held-out view.
            mask=np.zeros((len(ii),k),'float32');j=rng.integers(k,size=len(ii))
            mask[np.arange(len(ii)),j]=1
            sel=rng.random(len(ii))<.23;mask[np.flatnonzero(sel),rng.integers(k,size=sel.sum())]=1
            mm=mask[:,G]
            inp=np.c_[x*(1-mm),mask]
            W,b,U,c,V,r=params
            h=np.tanh(inp@W+b);z=np.tanh(h@U+c);pred=z@V+r
            # robust reconstruction objective, only intentionally masked features
            e=pred-x;wt=mm*gw;dlt=np.clip(e,-2.5,2.5)*wt/max(wt.sum(),1)
            dz=(dlt@V.T)*(1-z*z);dh=(dz@U.T)*(1-h*h)
            grads=[inp.T@dh,dh.sum(0),h.T@dz,dz.sum(0),z.T@dlt,dlt.sum(0)]
            step+=1;lr=.003*(.3+.7*(1-ep/epochs))
            for z0 in range(len(params)):
                g=grads[z0]+(.00015*params[z0] if params[z0].ndim==2 else 0)
                m[z0]=.9*m[z0]+.1*g;v[z0]=.999*v[z0]+.001*g*g
                params[z0]-=lr*(m[z0]/(1-.9**step))/(np.sqrt(v[z0]/(1-.999**step))+1e-7)
    return params

def encode(A,G,params):
    n,d=A.shape;k=int(G.max())+1;W,b,U,c,V,r=params
    def f(mask):
        h=np.tanh(np.c_[A*(1-mask[:,G]),mask]@W+b);z=np.tanh(h@U+c)
        return z,z@V+r
    emb,_=f(np.zeros((n,k),'float32'));recon=np.zeros_like(A);err=[];zs=[]
    for j in range(k):
        mask=np.zeros((n,k),'float32');mask[:,j]=1
        z,p=f(mask);ix=G==j;recon[:,ix]=p[:,ix]
        delta=A[:,ix]-p[:,ix];err.extend([np.mean(abs(delta),axis=1),np.sqrt(np.mean(delta**2,axis=1)),np.max(abs(delta),axis=1)])
        zs.append(z)
    # target-independent anomalies, view-specific conditional predictions, bottleneck.
    return np.c_[emb,np.mean(zs,axis=0),recon,A-recon,np.column_stack(err)].astype('float32')

def representation(ref,q,seed=106,epochs=85):
    A,B,G=views(ref,q);w=train(A,G,seed,epochs)
    X,V=encode(A,G,w),encode(B,G,w)
    # reduce highly correlated feature heads; PCA fit on reference only.
    sc=StandardScaler().fit(X);X=np.clip(sc.transform(X),-5,5);V=np.clip(sc.transform(V),-5,5)
    pc=PCA(n_components=40,svd_solver='randomized',random_state=seed).fit(X)
    return np.c_[pc.transform(X),X[:,-18:]],np.c_[pc.transform(V),V[:,-18:]]
