from model import *
from pathlib import Path
import hashlib
import json
from scipy.stats import t as student

ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent
TRAIN_SHA='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def load():
    p=ROOT/'data/train.csv'; assert sha(p)==TRAIN_SHA
    allowed=set(TECH_CAT+OTHER_CAT+TECH_NUM+OTHER_NUM)-{'log_km','option_count'}
    allowed.update(('model','km','price_firm','price_mad','discount'))
    d=pd.read_csv(p,usecols=lambda c:c in allowed or c.startswith('opt_'))
    y=d.discount.to_numpy(float)
    assert np.isfinite(y).all() and (y>=0).all() and not ((y>0)&(y<.3)).any()
    return d

def direct_matrix(X,u,m,center,scale):
    v=np.clip((u-center)/scale,-4,4)
    return sparse.hstack([X,sparse.csr_matrix(np.column_stack([v,np.maximum(v+1,0),
         np.maximum(v,0),np.maximum(v-1,0),v*m]))],format='csr')

class Pipeline:
    def fit(self,tr,deadline):
        assert tr.price_firm.eq(0).all()
        self.features=Features().fit(tr); X,T,m=self.features.transform(tr)
        y=tr.discount.to_numpy(float); k=classes(y)
        u=np.log(price(tr.price_mad.to_numpy())); assert np.isfinite(u).all()
        self.center=float(np.median(u)); self.scale=float(max(np.std(u),1e-6))
        self.limits=np.quantile(u,[.01,.99]); self.support=empirical_support(y,k)
        self.prior=Ordinal().fit(X,k,deadline)
        self.direct=Ordinal().fit(direct_matrix(X,u,m,self.center,self.scale),k,deadline)
        self.inv=PriceLikelihood(True).fit(T,k,m,u,deadline)
        self.inv0=PriceLikelihood(False).fit(T,k,m,u,deadline)
        self.info={a:getattr(self,a).info for a in ('prior','direct','inv','inv0')}
        assert self.features.tech.get_feature_names_out()[0]=='intercept'
        return self

    def predict(self,q):
        # q contains only permitted covariates and displayed price, never discount.
        assert 'discount' not in q.columns
        X,T,m=self.features.transform(q); u=np.log(price(q.price_mad.to_numpy()))
        prior=self.prior.predict(X)
        direct=self.direct.predict(direct_matrix(X,u,m,self.center,self.scale))
        ll=self.inv.logpdf(T,m,u); ll0=self.inv0.logpdf(T,m,u)
        inv=posterior(prior,ll); inv0=posterior(prior,ll0)
        clipll=self.inv.logpdf(T,m,np.clip(u,*self.limits)); clipped=posterior(prior,clipll)
        probs=dict(prior=prior,direct=direct,inv=inv,inv0=inv0,clip=clipped)
        for p in probs.values():
            assert np.isfinite(p).all() and (p>=-1e-12).all() and np.max(abs(p.sum(axis=1)-1))<1e-10
        preds={name:median(p,self.support) for name,p in probs.items()}
        mu=self.inv.locations(T,m); scales=np.exp(self.inv.scales[m,None])
        pit=student.cdf((u[:,None]-mu)/scales,df=5)
        return preds,probs,dict(loglike=ll,loglike0=ll0,price_pit=pit,
                                  price_log=u,price_clipped=(u<self.limits[0])|(u>self.limits[1]))

    def parameters(self):
        out=dict(center=np.array(self.center),scale=np.array(self.scale),limits=self.limits,
            numeric_median=self.features.med,numeric_std=self.features.std,
            all_names=self.features.all.get_feature_names_out().astype(str),
            tech_names=self.features.tech.get_feature_names_out().astype(str))
        for name in ('prior','direct'):
            model=getattr(self,name)
            out.update({name+'_beta':model.beta,name+'_thresholds':model.thresholds,
                        name+'_zero_coef':model.zero.coef_,name+'_zero_intercept':model.zero.intercept_})
        for name in ('inv','inv0'):
            model=getattr(self,name); out[name+'_beta']=model.beta; out[name+'_scales']=model.scales
        for j,(v,c) in enumerate(self.support): out[f'support_{j}']=v; out[f'cdf_{j}']=c
        return out
