import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'deliverables/P96'))
import numpy as np,pandas as pd
from scipy.special import expit
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from market_features import normalize
from calibration import CUTS,GRID,median
from concurrent.futures import ProcessPoolExecutor

# Neural cumulative distribution from a softmax of mutually exclusive target bins.
# No query discount is read. All transformations are fit on the reference rows.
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

def design(A,B,tr,q,rich):
    if rich:
        r,s,ca,cb=raw(tr,q);A=np.column_stack([A,r]);B=np.column_stack([B,s])
    else:ca=cb=None
    imp=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True);a=imp.fit_transform(A);b=imp.transform(B)
    sc=StandardScaler();a=np.clip(sc.fit_transform(a),-4,4);b=np.clip(sc.transform(b),-4,4)
    if rich:
        a=np.column_stack([a,ca]);b=np.column_stack([b,cb])
    return a.astype(np.float32),b.astype(np.float32)

def softmax(z):
    z=z-z.max(1,keepdims=True);e=np.exp(z);return e/e.sum(1,keepdims=True)
def slope(f):return np.cumsum(f,axis=1)[:,:-1]
def med(F):
    return np.array([0 if r[0]>=.5 else .3 if r[1]>=.5 else np.interp(.5,r[1:],CUTS[1:]) for r in F])

def fit(a,y,p,missing,seed,width=32,epochs=80,mode='cdf',mw=1.,pen=.001):
    rng=np.random.default_rng(seed);n,d=a.shape;k=len(CUTS)+1
    counts=np.bincount(np.searchsorted(CUTS,y,side='left'),minlength=k)+.5
    freq=counts/counts.sum();prior=np.log(freq).astype(np.float32)
    target=(y[:,None]<=CUTS).astype(np.float32);cat=np.searchsorted(CUTS,y,side='left')
    # Threshold weighting focuses on median neighborhood without using unseen query y.
    W=np.broadcast_to(np.ones(len(CUTS),np.float32),(n,len(CUTS))).copy()
    # .3 and zero are particularly important for exact atoms.
    W[:,:2]*=1.5
    if mode=='focus':
        W*=.35+1.8*np.exp(-np.abs(np.log1p(p[:,None])-np.log1p(CUTS)[None,:])/.65)
    if mode=='crps':
        W*=np.r_[.5,np.diff(CUTS)]**.6
    W/=W.mean()
    weights=np.where(missing,mw,1.).astype(np.float32);weights/=weights.mean()
    # One-layer nonlinear interactions with a direct linear residual to stabilize small data.
    pars=[rng.normal(0,.65/np.sqrt(d),(d,width)).astype(np.float32),np.zeros(width,np.float32),
          rng.normal(0,.1/np.sqrt(width),(width,k)).astype(np.float32),prior.copy(),
          np.zeros((d,k),np.float32)]
    m=[np.zeros_like(v) for v in pars];v=[np.zeros_like(z) for z in pars];step=0
    snapshots=[]
    for ep in range(epochs):
        for ids in np.array_split(rng.permutation(n),int(np.ceil(n/256))):
            x=a[ids];u=x@pars[0]+pars[1];h=np.tanh(u);mask=(rng.random(h.shape)>.12).astype(np.float32)/.88;hd=h*mask
            z=hd@pars[2]+pars[3]+x@pars[4];pro=softmax(z);F=np.clip(slope(pro),1e-5,1-1e-5)
            # BCE on CDF and a small multinomial log likelihood; gradients via softmax.
            Wb=W[ids]*weights[ids,None]
            if mode=='crps':
                g=2*(F-target[ids])*Wb/len(CUTS)
            else:g=(F-target[ids])/(F*(1-F))*Wb/len(CUTS)
            gp=np.column_stack([np.cumsum(g[:,::-1],axis=1)[:,::-1],np.zeros(len(x),np.float32)])
            g=(gp-(gp*pro).sum(1,keepdims=True))*pro
            ce=pro.copy();ce[np.arange(len(x)),cat[ids]]-=1
            g=(g+.18*weights[ids,None]*ce)/len(x)
            gh=g@pars[2].T*mask*(1-h*h)
            grads=[x.T@gh+pen*pars[0],gh.sum(0),hd.T@g+pen*pars[2],g.sum(0),x.T@g+3*pen*pars[4]]
            step+=1;rate=.004*(1-.75*ep/epochs)
            for j,grad in enumerate(grads):
                m[j]=.9*m[j]+.1*grad;v[j]=.999*v[j]+.001*grad*grad
                pars[j]-=rate*m[j]/(1-.9**step)/(np.sqrt(v[j]/(1-.999**step))+1e-7)
        if ep+1 in (20,40,60,80):snapshots.append((ep+1,[z.copy() for z in pars]))
    return snapshots

def distribution(a,pars):
    h=np.tanh(a@pars[0]+pars[1]);return slope(softmax(h@pars[2]+pars[3]+a@pars[4]))

def predict(C,y,p,D,pv,T4,P94,P95,P96,M,Mq,tr,q,configs=None):
    X=np.column_stack([C,M]);V=np.column_stack([D,Mq]);ors={}
    missing=tr.km.isna().to_numpy();missq=q.km.isna().to_numpy()
    cfgs=configs or [('compact',False,'cdf',1.,.002,32),('rich',True,'cdf',1.,.003,48),('rich_focus',True,'focus',1.,.003,48),('rich_tail',True,'focus',3.,.003,48),('rich_crps',True,'crps',1.,.003,48)]
    for key,rich,mode,w,pen,width in cfgs:
        a,_=design(X,V,tr,q,rich)
        qs={}
        for name,anchor in [('raw',pv),('T4',T4),('mix',.5*(T4+P96)),('P96',P96)]:
            v=V.copy();v[:,:3]=np.maximum(0,v[:,:3]+(anchor-pv)[:,None])
            _,b=design(X,v,tr,q,rich);qs[name]=b
        for seed in [97,197]:
            snaps=fit(a,y,p,missing,seed,width=width,mode=mode,mw=w,pen=pen)
            for ep,ss in snaps:
                for name,b in qs.items():
                    k=f'{key}_{name}_{ep}'
                    r=distribution(b,ss)
                    ors[k]=ors.get(k,0)+r/2
    return {k:med(r) for k,r in ors.items()}

def cached_arrays(seed,f,d):
    z=np.load(ROOT/f'artifacts/research/campagne_p83_quater_reprise/fold_{seed}_{f}.npz')
    it,iv=z['train_idx'],z['idx'];vv=[np.load(ROOT/f'p95_work/features_{seed}_{f}_{k}.npz') for k in range(5)]
    mm=[np.load(ROOT/f'p96_work/market_{seed}_{f}_{k}.npz') for k in range(5)]
    j=np.concatenate([r['iv'] for r in vv[:4]]);order=np.argsort(j);t=np.sort(it)
    assert np.array_equal(j[order],t) and np.array_equal(vv[4]['iv'],iv)
    assert all(np.array_equal(a['iv'],b['iv']) and np.array_equal(a['it'],b['it']) for a,b in zip(vv,mm))
    C,p=[np.concatenate([r[k] for r in vv[:4]])[order] for k in ['C','p']];D,pv=[vv[4][k] for k in ['C','p']]
    M=np.concatenate([r['M'] for r in mm[:4]])[order];Mq=mm[4]['M']
    return t,iv,C,p,D,pv,M,Mq,z['T4']

def run(job):
    s,f=job;d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d)
    tr,q=d.iloc[it],d.iloc[iv];ref=pd.read_csv(ROOT/f'deliverables/P96/oof_{s}.csv').set_index('idx').loc[iv]
    assert np.array_equal(ref.id,q.id) and np.allclose(ref.T4,T4)
    r=predict(C,tr.discount.to_numpy(),p,D,pv,T4,ref.P94.to_numpy(),ref.P95.to_numpy(),ref.P96.to_numpy(),M,Mq,tr,q)
    out=pd.DataFrame(dict(idx=iv,fold=f,y=q.discount.to_numpy(),P96=ref.P96.to_numpy(),**r))
    out.to_csv(ROOT/f'p97_work/neural_{s}_{f}.csv',index=False)
    g={k:np.mean(abs(out.y-(.75*out.P96+.25*out[k]))) for k in r}
    print(s,f,'P96',abs(out.y-out.P96).mean(),'best',sorted(g.items(),key=lambda a:a[1])[:5],flush=True)

if __name__=='__main__':
    jobs=[(s,f) for s in [84471613,84471614] for f in range(1,6)]
    with ProcessPoolExecutor(max_workers=8) as ex:list(ex.map(run,jobs))
