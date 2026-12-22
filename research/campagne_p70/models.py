"""P70 conditional marginals and constrained Bernstein copula."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import ctypes, time
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit, logit, log_expit, stdtr, betainc, betaincc
from sklearn.preprocessing import StandardScaler, SplineTransformer, OneHotEncoder

CUTS=np.array([0.,.3,1.,3.,5.,8.,12.,16.,22.,30.,40.])
def limit_cpu():
    if os.name=='nt':
        k=ctypes.windll.kernel32; k.GetCurrentProcess.restype=ctypes.c_void_p
        h=k.GetCurrentProcess(); p=ctypes.c_size_t(); s=ctypes.c_size_t()
        if not k.GetProcessAffinityMask(ctypes.c_void_p(h),ctypes.byref(p),ctypes.byref(s)): raise RuntimeError('affinity')
        bits=[1<<i for i in range(8*ctypes.sizeof(p)) if p.value&(1<<i)]
        n=max(1,len(bits)//2)
        if not k.SetProcessAffinityMask(ctypes.c_void_p(h),ctypes.c_size_t(sum(bits[:n]))): raise RuntimeError('affinity')
        return n
    cpus=sorted(os.sched_getaffinity(0)); os.sched_setaffinity(0,cpus[:max(1,len(cpus)//2)])
    return max(1,len(cpus)//2)

def price(d):
    p=d.price_mad.to_numpy(float); p=np.where(p<1000,p*1000,p)
    if not np.all(p>0): raise ValueError('nonpositive price')
    return p

class Design:
    cats=['make','model','version','fuel','gearbox','body_type','color','origin','service_history','seller_type','city']
    def raw(self,d):
        age=np.maximum(2026-d.reg_year.to_numpy(float),0); km=d.km.to_numpy(float)
        e=d.engine_l.to_numpy(float); e=np.where(e>10,e/1000,e)
        center=self.centers.reindex(d.city).to_numpy(float)
        center=np.where(np.isfinite(center),center,self.global_center)
        out=pd.DataFrame(dict(age=age,engine=e,fiscal=d.fiscal_power.to_numpy(float),
            logkm=np.log1p(np.maximum(km,0)),km_year=km/np.maximum(age,1),
            photos=d.n_photos.to_numpy(float),ads=np.log1p(d.seller_n_ads.to_numpy(float)),
            tenure=d.seller_since_months.to_numpy(float),description=d.desc_length.to_numpy(float),
            title=d.title_length.to_numpy(float),verified=d.phone_verified.to_numpy(float),
            owner=d.first_owner.to_numpy(float),month=d.post_month.to_numpy(float),
            weekday=d.ad_weekday.to_numpy(float),hour=d.ad_hour.to_numpy(float),
            lat=d.lat.to_numpy(float)-center[:,0],lon=d.lon.to_numpy(float)-center[:,1]))
        for col in ['seats','doors']+[c for c in d if c.startswith('opt_')]: out[col]=d[col].to_numpy(float)
        return out
    def cat(self,d): return d[self.cats].astype('string').fillna('__NA__').astype(str)
    def fit(self,d):
        self.centers=d.groupby('city')[['lat','lon']].median(); self.global_center=d[['lat','lon']].median().to_numpy(float)
        x=self.raw(d); self.med=x.median().fillna(0); x=x.fillna(self.med)
        self.scaler=StandardScaler().fit(x); self.spl=[]
        for col in x:
            knots=np.unique(np.quantile(x[col],[0,.333333,.666667,1]))
            if len(knots)>=3:
                s=SplineTransformer(degree=2,knots=knots[:,None],include_bias=False,extrapolation='constant')
                s.fit(x[[col]]); self.spl.append((col,s))
        self.enc=OneHotEncoder(handle_unknown='ignore',min_frequency=10,sparse_output=True).fit(self.cat(d))
        return self
    def transform(self,d):
        raw=self.raw(d); x=raw.fillna(self.med); std=self.scaler.transform(x)
        age=std[:,x.columns.get_loc('age')]; km=std[:,x.columns.get_loc('logkm')]
        parts=[sparse.csr_matrix(np.ones((len(d),1))),sparse.csr_matrix(std),
               sparse.csr_matrix(raw.isna().to_numpy(float)),sparse.csr_matrix((age*km)[:,None])]
        parts.extend(sparse.csr_matrix(s.transform(x[[col]])) for col,s in self.spl)
        parts.append(self.enc.transform(self.cat(d)))
        return sparse.hstack(parts,format='csr')

def optimize(fun,t,bounds=None,deadline=np.inf):
    def wrapped(x):
        if time.perf_counter()>deadline: raise TimeoutError('P70 budget')
        return fun(x)
    rng=np.random.default_rng(700001); v=rng.normal(size=len(t)); v/=np.linalg.norm(v); eps=1e-5
    f,g=wrapped(t); check=abs((wrapped(t+eps*v)[0]-wrapped(t-eps*v)[0])/(2*eps)-g@v)
    if check>1e-4: raise AssertionError(f'gradient {check}')
    r=minimize(wrapped,t,jac=True,method='L-BFGS-B',bounds=bounds,
               options=dict(maxiter=1500,maxcor=30,ftol=1e-10,gtol=1e-5,maxls=30))
    if not r.success: raise RuntimeError(f'optimizer: {r.message}, gradient {np.linalg.norm(r.jac)}')
    return r.x,dict(iterations=int(r.nit),gradient_norm=float(np.linalg.norm(r.jac)),gradient_check=float(check),objective=float(r.fun))

class Price:
    def fit(self,d,X,deadline):
        y=np.log(price(d)); n,p=X.shape
        age=(d.reg_year.to_numpy(float)-2013)/8; miss=d.km.isna().to_numpy(float)
        S=np.column_stack([np.ones(n),age,miss]); penalty=np.ones(p); penalty[0]=0
        t=np.zeros(p+3); t[0]=y.mean(); t[p]=logit(np.clip((np.log(y.std())+4)/6,.01,.99))
        def obj(t):
            b=t[:p]; g=t[p:]; mu=np.asarray(X@b).ravel(); s=expit(S@g); ls=-4+6*s; sig=np.exp(ls)
            r=(y-mu)/sig; nu=5.
            loss=np.sum(ls+3*np.log1p(r*r/nu))+2.5*(b*penalty)@b+2.5*g[1:]@g[1:]
            dm=-6*r/(sig*(nu+r*r)); ds=1-6*r*r/(nu+r*r)
            gb=np.asarray(X.T@dm).ravel()+5*b*penalty
            gg=S.T@(ds*6*s*(1-s)); gg[1:]+=5*g[1:]
            return float(loss),np.r_[gb,gg]
        self.t,self.info=optimize(obj,t,deadline=deadline); self.p=p
        return self
    def parameters(self,d,X):
        mu=np.asarray(X@self.t[:self.p]).ravel()
        S=np.column_stack([np.ones(len(d)),(d.reg_year.to_numpy(float)-2013)/8,d.km.isna().to_numpy(float)])
        sig=np.exp(-4+6*expit(S@self.t[self.p:])); return mu,sig
    def bounds(self,d,X):
        mu,sig=self.parameters(d,X); p=price(d); center=np.floor((p+250)/500)*500
        lo=np.maximum(0,center-250); hi=center+250
        zl=np.where(lo>0,(np.log(np.maximum(lo,1e-300))-mu)/sig,-np.inf); zh=(np.log(hi)-mu)/sig
        a=stdtr(5,zl); b=stdtr(5,zh)
        width=np.where(zl>0,stdtr(5,-zl)-stdtr(5,-zh),b-a)
        if np.any(width<=0): raise ArithmeticError('price PIT interval underflow')
        return a,np.clip(a+width,0,1),mu,sig

class Ordinal:
    def fit(self,X,y,deadline):
        # X has an intercept column. Thresholds absorb it.
        X=X[:,1:]; n,p=X.shape; c=np.searchsorted(CUTS,y,side='left'); m=len(CUTS)
        freq=np.bincount(c,minlength=m+1); cum=np.clip(np.cumsum(freq)[:-1]/n,.0001,.9999)
        theta=logit(cum); dif=np.maximum(np.diff(theta),.01)
        t=np.r_[np.zeros(p),theta[0],np.log(np.expm1(dif))]
        def unpack(t):
            b=t[:p]; raw=t[p:]; th=np.r_[raw[0],raw[0]+np.cumsum(np.logaddexp(0,raw[1:]))]
            return b,raw,th
        def obj(t):
            b,raw,th=unpack(t); eta=np.asarray(X@b).ravel()
            lo=np.r_[-np.inf,th][c]-eta; hi=np.r_[th,np.inf][c]-eta
            lp=log_expit(hi)+log_expit(-lo)+np.log(-np.expm1(lo-hi))
            lfhi=log_expit(hi)+log_expit(-hi); lflo=log_expit(lo)+log_expit(-lo)
            fh=np.exp(lfhi-lp); fl=np.exp(lflo-lp)
            loss=-lp.sum()+2.5*b@b; gb=np.asarray(X.T@(fh-fl)).ravel()+5*b
            gt=np.bincount(c[c<m],weights=-fh[c<m],minlength=m)+np.bincount(c[c>0]-1,weights=fl[c>0],minlength=m)
            gr=np.r_[gt.sum(),expit(raw[1:])*np.cumsum(gt[::-1])[::-1][1:]]
            return float(loss),np.r_[gb,gr]
        self.t,self.info=optimize(obj,t,deadline=deadline); self.p=p
        raw=self.t[p:]; self.theta=np.r_[raw[0],raw[0]+np.cumsum(np.logaddexp(0,raw[1:]))]
        return self
    def probs(self,X):
        eta=np.asarray(X[:,1:]@self.t[:self.p]).ravel()
        cdf=expit(self.theta[None,:]-eta[:,None])
        p=np.diff(np.column_stack([np.zeros(len(eta)),cdf,np.ones(len(eta))]),axis=1)
        p=np.maximum(p,1e-15); return p/p.sum(axis=1,keepdims=True)

def class_bounds(probs,y):
    c=np.searchsorted(CUTS,y,side='left'); cum=np.clip(np.column_stack([np.zeros(len(y)),np.cumsum(probs,axis=1)]),0,1)
    return cum[np.arange(len(y)),c],cum[np.arange(len(y)),c+1]

def beta_parts(lo,hi):
    a=np.arange(1,5); b=5-a
    lo=lo[:,None]; hi=hi[:,None]
    return np.where(lo>.5,betaincc(a,b,lo)-betaincc(a,b,hi),betainc(a,b,hi)-betainc(a,b,lo))

class Copula:
    def fit(self,ul,uh,vl,vh,deadline,prior=None):
        du=uh-ul; dv=vh-vl
        if np.any(du<=0) or np.any(dv<=0): raise ArithmeticError('empty PIT interval')
        U=beta_parts(ul,uh)/du[:,None]; V=beta_parts(vl,vh)/dv[:,None]
        M=(U[:,:,None]*V[:,None,:]).reshape(-1,16)
        ref=np.full(16,1/16) if prior is None else np.asarray(prior).reshape(16)
        def obj(w):
            if time.perf_counter()>deadline: raise TimeoutError('copula budget')
            z=M@w
            return float(-np.log(z).sum()+25*np.sum(w*np.log(w/ref))),-M.T@(1/z)+25*(np.log(w/ref)+1)
        C=np.zeros((7,16))
        for i in range(4): C[i,4*i:4*i+4]=1
        for j in range(3): C[4+j,j::4]=1
        r=minimize(obj,ref.copy(),jac=True,method='SLSQP',bounds=[(1e-9,.25)]*16,
            constraints=[dict(type='eq',fun=lambda w:C@w-.25,jac=lambda w:C)],
            options=dict(maxiter=1000,ftol=1e-10))
        if not r.success: raise RuntimeError('copula '+r.message)
        self.w=r.x.reshape(4,4); self.info=dict(objective=float(r.fun),iterations=int(r.nit),
            max_margin_error=float(max(abs(self.w.sum(0)-.25).max(),abs(self.w.sum(1)-.25).max())),
            min_weight=float(self.w.min()),distance_independence=float(np.linalg.norm(self.w-1/16)))
        assert self.info['max_margin_error']<1e-8
        return self
    def median_rank(self,ul,uh):
        U=beta_parts(ul,uh)/(uh-ul)[:,None]; weights=U@self.w
        assert abs(weights.sum(axis=1)-1).max()<1e-7
        lo=np.zeros(len(ul)); hi=np.ones(len(ul)); a=np.arange(1,5); b=5-a
        for _ in range(45):
            mid=(lo+hi)/2; f=(weights*betainc(a,b,mid[:,None])).sum(axis=1)
            lo=np.where(f<.5,mid,lo); hi=np.where(f>=.5,mid,hi)
        return (lo+hi)/2,weights

def empirical_support(y):
    c=np.searchsorted(CUTS,y,side='left')
    return [np.sort(y[c==j]) for j in range(len(CUTS)+1)]

def quantile(probs,rank,support):
    cum=np.cumsum(probs,axis=1); out=np.empty(len(probs))
    for i,r in enumerate(rank):
        j=min(int(np.searchsorted(cum[i],r,side='left')),len(support)-1)
        before=0. if j==0 else cum[i,j-1]; u=np.clip((r-before)/probs[i,j],0,1)
        vals=support[j]
        if len(vals): out[i]=vals[min(max(int(np.ceil(u*len(vals)))-1,0),len(vals)-1)]
        else:
            low=0. if j==0 else CUTS[j-1]; high=CUTS[j] if j<len(CUTS) else 100.
            out[i]=low+u*(high-low)
    return out
