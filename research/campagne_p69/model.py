"""Penalized three-response spatial model; no pretrained components."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import ctypes, time
import numpy as np
import pandas as pd
from scipy import sparse, linalg
from scipy.special import expit, logit, log_ndtr
from scipy.optimize import minimize
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

def limit_cpu():
    if os.name=='nt':
        k=ctypes.windll.kernel32
        k.GetCurrentProcess.restype=ctypes.c_void_p
        h=k.GetCurrentProcess(); pm=ctypes.c_size_t(); sm=ctypes.c_size_t()
        if not k.GetProcessAffinityMask(ctypes.c_void_p(h),ctypes.byref(pm),ctypes.byref(sm)):
            raise RuntimeError('Cannot inspect CPU affinity')
        bits=[1<<i for i in range(8*ctypes.sizeof(pm)) if pm.value & (1<<i)]
        if not k.SetProcessAffinityMask(ctypes.c_void_p(h),ctypes.c_size_t(sum(bits[:max(1,len(bits)//2)]))):
            raise RuntimeError('Cannot limit CPU affinity')
        return max(1,len(bits)//2)
    if hasattr(os,'sched_getaffinity'):
        cpus=sorted(os.sched_getaffinity(0)); os.sched_setaffinity(0,cpus[:max(1,len(cpus)//2)])
        return max(1,len(cpus)//2)
    raise RuntimeError('Cannot enforce CPU limit')

def numeric(d):
    p=np.where(d.price_mad.to_numpy(float)<1000,d.price_mad.to_numpy(float)*1000,d.price_mad.to_numpy(float))
    e=np.where(d.engine_l.to_numpy(float)>10,d.engine_l.to_numpy(float)/1000,d.engine_l.to_numpy(float))
    if not np.all(p>0) or not np.all(e>0): raise ValueError('Nonpositive price/engine')
    km=d.km.to_numpy(float); age=np.maximum(2026-d.reg_year.to_numpy(float),0)
    return pd.DataFrame(dict(log_price=np.log(p),year=d.reg_year.to_numpy(float),engine=e,
        fiscal=d.fiscal_power.to_numpy(float),log_km=np.log1p(np.maximum(km,0)),
        km_year=km/np.maximum(age,1),photos=d.n_photos.to_numpy(float),
        log_ads=np.log1p(d.seller_n_ads.to_numpy(float)),tenure=d.seller_since_months.to_numpy(float),
        description=d.desc_length.to_numpy(float),title=d.title_length.to_numpy(float),
        verified=d.phone_verified.to_numpy(float),owner=d.first_owner.to_numpy(float),
        month=d.post_month.to_numpy(float),weekday=d.ad_weekday.to_numpy(float),hour=d.ad_hour.to_numpy(float)))

class Design:
    cats=['make','model','fuel','gearbox','body_type','color','origin','service_history','seller_type','city']
    def cat(self,d):
        c=d[self.cats].copy().astype('string').fillna('__NA__').astype(str)
        c['model_key']=c['make']+'|'+c['model']; return c
    def fit(self,d):
        x=numeric(d); self.med=x.median().fillna(0); x=x.fillna(self.med)
        self.scaler=StandardScaler().fit(x); self.spl=[]
        for col in x:
            knots=np.unique(np.quantile(x[col],[0,.333333,.666667,1]))
            if len(knots)>=3:
                s=SplineTransformer(degree=2,knots=knots[:,None],include_bias=False,extrapolation='constant')
                s.fit(x[[col]]); self.spl.append((col,s))
        self.enc=OneHotEncoder(handle_unknown='ignore',min_frequency=10,sparse_output=True).fit(self.cat(d))
        self.mod=OneHotEncoder(handle_unknown='ignore',min_frequency=10,sparse_output=True).fit(self.cat(d)[['model_key']])
        return self
    def transform(self,d):
        raw=numeric(d); x=raw.fillna(self.med); std=self.scaler.transform(x)
        parts=[sparse.csr_matrix(np.ones((len(d),1))),sparse.csr_matrix(std),
            sparse.csr_matrix(raw.isna().to_numpy(float))]
        parts.extend(sparse.csr_matrix(s.transform(x[[col]])) for col,s in self.spl)
        cats=self.cat(d); parts.append(self.enc.transform(cats))
        ix={c:i for i,c in enumerate(x.columns)}
        lp=std[:,ix['log_price']]; yr=std[:,ix['year']]; km=std[:,ix['log_km']]
        parts.append(sparse.csr_matrix(np.column_stack([lp*yr,yr*km])))
        parts.append(self.mod.transform(cats[['model_key']]).multiply((.5*lp)[:,None]))
        return sparse.hstack(parts,format='csr')

def matern(a,b):
    r=np.sqrt(3)*np.sqrt(((a[:,None,:]-b[None,:,:])**2).sum(axis=2))/.015
    return (1+r)*np.exp(-r)

def sites(coords):
    pts=np.unique(np.round(coords/.01)*.01,axis=0)
    if len(pts)<=40: return pts
    chosen=[int(np.argmin(((pts-np.median(pts,axis=0))**2).sum(axis=1)))]
    dist=((pts-pts[chosen[0]])**2).sum(axis=1)
    for _ in range(39):
        j=int(np.argmax(dist)); chosen.append(j)
        dist=np.minimum(dist,((pts-pts[j])**2).sum(axis=1))
    return pts[chosen]

class Field:
    def fit(self,d):
        self.blocks={}; off=0
        for city,idx in d.groupby('city',sort=True).indices.items():
            xy=d.iloc[idx][['lat','lon']].to_numpy(float); pts=sites(xy)
            L=linalg.cholesky(matern(pts,pts)+np.eye(len(pts))*1e-6,lower=True)
            raw=linalg.solve_triangular(L,matern(xy,pts).T,lower=True).T
            self.blocks[city]=(off,pts,L,raw.mean(axis=0)); off+=len(pts)
        self.size=off; return self
    def transform(self,d):
        rows=[]; cols=[]; values=[]
        for city,idx in d.groupby('city',sort=False).indices.items():
            if city not in self.blocks: continue
            off,pts,L,mean=self.blocks[city]; xy=d.iloc[idx][['lat','lon']].to_numpy(float)
            b=linalg.solve_triangular(L,matern(xy,pts).T,lower=True).T-mean
            rows.extend(np.repeat(idx,len(pts))); cols.extend(np.tile(np.arange(off,off+len(pts)),len(idx)))
            values.extend(b.ravel())
        return sparse.csr_matrix((values,(rows,cols)),shape=(len(d),self.size))

def logdiff(a,b):
    return a+np.log(-np.expm1(np.minimum(b-a,-1e-15)))

def interval(a,b,mu,ls):
    sig=np.exp(ls); l=(a-mu)/sig; h=(b-mu)/sig
    lm=np.where(l>0,logdiff(log_ndtr(-l),log_ndtr(-h)),logdiff(log_ndtr(h),log_ndtr(l)))
    pl=np.exp(-.5*l*l-.5*np.log(2*np.pi)-lm); ph=np.exp(-.5*h*h-.5*np.log(2*np.pi)-lm)
    return lm,(pl-ph)/sig,l*pl-h*ph

LOW=np.log(.05); HIGH=np.log(99.7)
def tail_ll(y,mu,ls):
    lo=np.log(np.maximum(.35,y-.05)-.3); hi=np.log(np.minimum(100.,y+.05)-.3)
    v,dm,ds=interval(lo,hi,mu,ls)
    z,zm,zs=interval(LOW,HIGH,mu,ls)
    return v-z,dm-zm,ds-zs

class Model:
    def __init__(self,kind,deadline): self.kind=kind; self.deadline=deadline
    def unpack(self,t):
        p=self.p; k=self.k; i=3*p
        betas=t[:i].reshape(3,p); gamma=t[i:i+3]; i+=3
        if self.kind=='A0': return betas,gamma,np.zeros(k),np.zeros(k),0.
        u=t[i:i+k]; i+=k
        if self.kind=='Asep': return betas,gamma,u,t[i:i+k],1.
        if self.kind=='A2': return betas,gamma,u,u,float(t[i])
        return betas,gamma,u,np.zeros(k),0.
    def fit(self,d):
        self.design=Design().fit(d); X=self.design.transform(d); self.p=X.shape[1]
        self.field=Field().fit(d); B=self.field.transform(d); self.k=B.shape[1] if self.kind!='A0' else 0
        if self.kind=='A0': B=sparse.csr_matrix((len(d),0))
        y=d.discount.to_numpy(float); zero=y==0; mid=np.isclose(y,.3); tail=y>.3+1e-8; pos=~zero
        assert np.all(zero|mid|tail) and tail.any() and zero.any() and mid.any()
        S=np.column_stack([np.ones(len(d)),d.reg_year.le(2011),d.km.isna()]).astype(float)
        p=self.p; k=self.k; size=3*p+3+(0 if self.kind=='A0' else k)+(k if self.kind=='Asep' else 0)+(self.kind=='A2')
        t=np.zeros(size); t[0]=logit(zero.mean()); t[p]=logit(mid.sum()/pos.sum())
        t[2*p]=np.log(y[tail]-.3).mean(); t[3*p]=logit(np.clip((np.log(y[tail]-.3).std()+2)/4,.01,.99))
        penalty=np.ones(p); penalty[0]=0
        def objective(t):
            if time.perf_counter()>self.deadline: raise TimeoutError('P69 optimization budget')
            beta,g,u,v,lam=self.unpack(t); eta=np.asarray(X@beta.T)
            su=np.asarray(B@u).ravel(); sv=np.asarray(B@v).ravel()
            z=eta[:,0]; m=eta[:,1]+su; mu=eta[:,2]-lam*sv
            sigraw=S@g; s=expit(sigraw); ls=-2+4*s
            loss=np.logaddexp(0,z).sum()-z[zero].sum()
            loss+=np.logaddexp(0,m[pos]).sum()-m[mid].sum()
            ll,dm,ds=tail_ll(y[tail],mu[tail],ls[tail]); loss-=ll.sum()
            dz=expit(z)-zero; dh=np.zeros(len(d)); dh[pos]=expit(m[pos])-mid[pos]
            dt=np.zeros(len(d)); dt[tail]=-dm
            dsall=np.zeros(len(d)); dsall[tail]=-ds*4*s[tail]*(1-s[tail])
            gb=np.column_stack([X.T@dz,X.T@dh,X.T@dt]).T+5*beta*penalty
            gg=S.T@dsall; gg[1:]+=5*g[1:]
            loss+=2.5*np.sum((beta*penalty)**2)+2.5*np.sum(g[1:]**2)
            grad=[gb.ravel(),gg]
            if self.kind!='A0':
                gu=np.asarray(B.T@dh).ravel()+u
                loss+=.5*u@u
                if self.kind=='A2': gu-=lam*np.asarray(B.T@dt).ravel()
                grad.append(gu)
                if self.kind=='Asep':
                    grad.append(-np.asarray(B.T@dt).ravel()+v); loss+=.5*v@v
                if self.kind=='A2':
                    grad.append(np.array([-dt@sv+lam])); loss+=.5*lam**2
            return float(loss),np.concatenate(grad)
        rng=np.random.default_rng(690001); direction=rng.normal(size=size); direction/=np.linalg.norm(direction)
        value,grad=objective(t); eps=1e-5
        numeric_grad=(objective(t+eps*direction)[0]-objective(t-eps*direction)[0])/(2*eps)
        grad_error=abs(numeric_grad-grad@direction)/max(1.,abs(numeric_grad))
        if grad_error>1e-4: raise AssertionError(f'Gradient check {grad_error}')
        bounds=[(None,None)]*size
        if self.kind=='A2': bounds[-1]=(0,5)
        if self.kind=='A2': t[-1]=.3
        res=minimize(objective,t,jac=True,method='L-BFGS-B',bounds=bounds,
            options={'maxiter':1500,'ftol':1e-10,'gtol':1e-5,'maxls':30,'maxcor':30})
        self.beta,self.gamma,self.u,self.v,self.lam=self.unpack(res.x)
        self.info=dict(success=bool(res.success),message=str(res.message),iterations=int(res.nit),
            objective=float(res.fun),gradient_norm=float(np.linalg.norm(res.jac)),gradient_check=float(grad_error),
            lambda_shared=float(self.lam),features=p,field_rank=k if self.kind!='A0' else 0)
        if not res.success: raise RuntimeError(f'{self.kind} did not converge: {self.info}')
        self.precision=None
        if self.kind!='A0':
            eta=np.asarray(X@self.beta.T); su=np.asarray(B@self.u).ravel(); sv=np.asarray(B@self.v).ravel()
            pm=expit(eta[:,1]+su); wm=np.where(pos,pm*(1-pm),0.)
            ls=-2+4*expit(S@self.gamma); mu=eta[:,2]-self.lam*sv
            h=1e-4; wt=np.zeros(len(d))
            wt[tail]=-(tail_ll(y[tail],mu[tail]+h,ls[tail])[1]-tail_ll(y[tail],mu[tail]-h,ls[tail])[1])/(2*h)
            if self.kind=='Asep': weights=[wm,wt]
            else: weights=[wm+self.lam**2*wt]
            self.precision=[]
            for w in weights:
                H=np.eye(k)+(B.T@B.multiply(w[:,None])).toarray()
                self.precision.append(linalg.cholesky((H+H.T)/2,lower=True))
        return self

    def predict(self,d):
        X=self.design.transform(d); eta=np.asarray(X@self.beta.T)
        S=np.column_stack([np.ones(len(d)),d.reg_year.le(2011),d.km.isna()]).astype(float)
        ls=-2+4*expit(S@self.gamma); p0=expit(eta[:,0])
        if self.kind=='A0':
            us=vs=np.zeros(len(d)); vu=vv=np.zeros(len(d))
        else:
            B=self.field.transform(d); us=np.asarray(B@self.u).ravel(); vs=np.asarray(B@self.v).ravel()
            def variance(L):
                z=linalg.solve_triangular(L,B.T.toarray(),lower=True)
                return np.maximum(0,(z*z).sum(axis=0))
            vu=variance(self.precision[0]); vv=variance(self.precision[1]) if self.kind=='Asep' else vu
        nodes,weights=np.polynomial.hermite.hermgauss(9); weights=weights/np.sqrt(np.pi)
        U=us[:,None]+np.sqrt(2*vu[:,None])*nodes
        pm=expit(eta[:,1,None]+U); pmbar=pm@weights
        if self.kind=='A2':
            mus=eta[:,2,None]-self.lam*U; joint=True
        else:
            mus=eta[:,2,None]-self.lam*(vs[:,None]+np.sqrt(2*vv[:,None])*nodes); joint=False
        def cdf_tail(t):
            bound=np.log(np.maximum(.35,np.minimum(100.,t+.05))-.3)[:,None]
            sig=np.exp(ls[:,None]); low=(LOW-mus)/sig; high=(HIGH-mus)/sig; x=(bound-mus)/sig
            lz=np.where(low>0,logdiff(log_ndtr(-low),log_ndtr(-high)),logdiff(log_ndtr(high),log_ndtr(low)))
            lx=np.where(low>0,logdiff(log_ndtr(-low),log_ndtr(-x)),logdiff(log_ndtr(x),log_ndtr(low)))
            return np.clip(np.exp(lx-lz),0,1)
        def cdf(t):
            f=cdf_tail(t)
            mixed=((pm+(1-pm)*f)@weights if joint else pmbar+(1-pmbar)*(f@weights))
            return p0+(1-p0)*mixed
        c03=p0+(1-p0)*pmbar
        lo=np.full(len(d),4,dtype=int); hi=np.full(len(d),1000,dtype=int)
        for _ in range(10):
            mid=(lo+hi)//2; f=cdf(mid/10)
            hi=np.where(f>=.5,mid,hi); lo=np.where(f<.5,mid+1,lo)
        pred=np.where(p0>=.5,0.,np.where(c03>=.5,.3,lo/10))
        assert np.isfinite(pred).all() and np.all((p0>=0)&(p0<=1)) and np.all((pmbar>=0)&(pmbar<=1))
        # Check monotonicity and median inversion on the discrete support.
        prev=cdf(np.full(len(d),.4)); nxt=cdf(np.full(len(d),1.))
        assert np.all(c03<=prev+1e-10) and np.all(prev<=nxt+1e-10) and np.all(nxt<=1+1e-10)
        grid=np.column_stack([p0,c03]+[cdf(np.full(len(d),v)) for v in (.4,.5,1.,3.,10.,30.,100.)])
        upper=np.where(pred==0,p0,np.where(pred==.3,c03,cdf(pred)))
        lower=np.where(pred==0,0.,np.where(pred==.3,p0,
            np.where(pred<=.4000001,c03,cdf(np.maximum(.4,pred-.1)))))
        checks=dict(max_monotonic_violation=float(max(0.,-np.diff(grid,axis=1).min())),
            max_normalization_error=float(abs(grid[:,-1]-1).max()),
            max_median_inequality_violation=float(max(0.,(.5-upper).max(),(lower-.5).max())))
        assert max(checks.values())<1e-7,checks
        self.info['prediction_checks']=checks
        return pred,p0,pmbar
