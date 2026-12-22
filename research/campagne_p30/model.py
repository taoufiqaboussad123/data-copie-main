"""Frozen H3: ordinal prior/direct model and Student-t price likelihood."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='4' if k=='OMP_NUM_THREADS' else '1'
import time
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize, brentq
from scipy.sparse.linalg import spsolve
from scipy.special import expit, log_expit, logit, logsumexp, gammaln
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from diagnostic import classes, price

def deadline_check(deadline):
    if time.perf_counter()>deadline: raise TimeoutError('P30 budget exhausted')

TECH_CAT=('make','fuel','gearbox','body_type','origin','first_owner','color')
TECH_NUM=('reg_year','log_km','engine_l','fiscal_power','seats','doors')
OTHER_CAT=('city','seller_type','service_history')
OTHER_NUM=('n_photos','title_length','desc_length','seller_n_ads','seller_since_months',
           'phone_verified','option_count')

def numeric(d):
    a=d.copy()
    a['log_km']=np.log1p(a.km.clip(lower=0))
    a['option_count']=a[[c for c in a.columns if c.startswith('opt_')]].fillna(0).sum(axis=1)
    return a[list(TECH_NUM)+list(OTHER_NUM)].apply(pd.to_numeric,errors='coerce')

def valstr(x): return '__NA__' if pd.isna(x) else str(x)

class Features:
    """Train-only scales and vocabularies; explicit allowlist excludes price and target."""
    def fit(self,d):
        n=numeric(d); self.med=n.median().fillna(0).to_numpy(float)
        self.std=n.std().fillna(1).clip(lower=1e-6).to_numpy(float)
        a,b=self.rows(d)
        self.all=DictVectorizer(sparse=True,sort=False).fit(a)
        self.tech=DictVectorizer(sparse=True,sort=False).fit(b)
        return self
    def rows(self,d):
        n=numeric(d).to_numpy(float); missing=~np.isfinite(n)
        v=np.clip((np.where(missing,self.med,n)-self.med)/self.std,-4,4)
        aa=[]; bb=[]
        for i, row in enumerate(d.itertuples(index=False)):
            r=row._asdict(); model=valstr(r.get('make'))+'|'+valstr(r.get('model'))
            tech={'intercept':1.,'model='+model:1.}
            for col in TECH_CAT: tech[col+'='+valstr(r.get(col))]=1.
            for j,col in enumerate(TECH_NUM):
                tech[col]=float(v[i,j]); tech[col+'_missing']=float(missing[i,j])
            year=v[i,0]; km=v[i,1]
            tech['year2']=year*year; tech['km_year']=km*year
            tech['model_year='+model]=float(year*.6)
            tech['make_year='+valstr(r.get('make'))]=float(year*.8)
            for knot in (-1.,0.,1.):
                tech['year_hinge_'+str(knot)]=max(year-knot,0.)
                tech['km_hinge_'+str(knot)]=max(km-knot,0.)
            allrow=tech.copy()
            for col in OTHER_CAT: allrow[col+'='+valstr(r.get(col))]=1.
            allrow['price_firm']=float(r['price_firm'])
            for j,col in enumerate(OTHER_NUM,len(TECH_NUM)):
                allrow[col]=float(v[i,j]); allrow[col+'_missing']=float(missing[i,j])
            allrow['missing_km_x_year']=float(missing[i,1]*year)
            aa.append(allrow); bb.append(tech)
        return aa,bb
    def transform(self,d):
        a,b=self.rows(d); x=self.all.transform(a).tocsr(); t=self.tech.transform(b).tocsr()
        x.eliminate_zeros(); t.eliminate_zeros()
        return x,t,d.km.isna().to_numpy(int)

def check_gradient(fun,p,indices):
    _,g=fun(p); errors=[]
    for j in sorted(set(indices)):
        a,b=p.copy(),p.copy(); a[j]+=1e-5; b[j]-=1e-5
        errors.append(abs((fun(a)[0]-fun(b)[0])/2e-5-g[j]))
    err=float(max(errors))
    if err>1e-4: raise RuntimeError(f'Gradient check failed: {err}')
    return err

class Ordinal:
    """Separate zero logit; proportional-odds likelihood for positive classes."""
    def fit(self,X,k,deadline):
        deadline_check(deadline)
        self.zero=LogisticRegression(C=1.,max_iter=500,solver='lbfgs').fit(X[:,1:],k==0)
        if self.zero.n_iter_[0]>=500: raise RuntimeError('Zero logit did not converge')
        mask=k>0; A=X[mask,1:]; y=k[mask]-1; n,d=A.shape
        assert np.array_equal(np.unique(y),np.arange(7))
        counts=np.bincount(y,minlength=7)
        c=logit(np.cumsum(counts)[:-1]/n)
        p=np.r_[np.zeros(d),c[0],np.log(np.expm1(np.diff(c)))]
        def unpack(p):
            return p[:d], np.r_[p[d],p[d]+np.cumsum(np.logaddexp(0,p[d+1:]))]
        def fun(p):
            deadline_check(deadline); beta,c=unpack(p); eta=A@beta
            da=np.zeros(n); db=np.zeros(n); ll=np.zeros(n)
            first=y==0; last=y==6; mid=~(first|last)
            b=c[0]-eta[first]; ll[first]=log_expit(b); db[first]=expit(-b)
            a=c[-1]-eta[last]; ll[last]=log_expit(-a); da[last]=-expit(a)
            a=c[y[mid]-1]-eta[mid]; b=c[y[mid]]-eta[mid]; gap=b-a
            ll[mid]=log_expit(b)+log_expit(-a)+np.log(-np.expm1(-gap))
            vg=1/np.expm1(np.minimum(gap,700)); da[mid]=-expit(a)-vg; db[mid]=expit(-b)+vg
            gc=np.zeros(6)
            np.add.at(gc,y[y>0]-1,da[y>0]); np.add.at(gc,y[y<6],db[y<6])
            gb=-(A.T@(-(da+db)))/n+2*.001*beta
            gc=-gc/n
            gt=np.r_[gc.sum(),np.cumsum(gc[:0:-1])[::-1]*expit(p[d+1:])]
            return float(-ll.mean()+.001*(beta@beta)),np.r_[gb,gt]
        err=check_gradient(fun,p,[0,d//2,d,d+1,len(p)-1])
        bounds=[(None,None)]*(d+1)+[(-8.,8.)]*5
        opt=minimize(fun,p,jac=True,method='L-BFGS-B',bounds=bounds,
                     options=dict(maxiter=500,ftol=1e-10,gtol=1e-6,maxls=40))
        if not opt.success: raise RuntimeError(f'Ordinal convergence: {opt.message}')
        self.beta,self.thresholds=unpack(opt.x)
        self.info=dict(iterations=int(opt.nit),objective=float(opt.fun),gradient_max=float(abs(opt.jac).max()),
                       gradient_check=err,success=bool(opt.success),zero_iterations=int(self.zero.n_iter_[0]))
        return self
    def predict(self,X):
        p0=self.zero.predict_proba(X[:,1:])[:,1]
        cdf=expit(self.thresholds[None,:]-(X[:,1:]@self.beta)[:,None])
        pos=np.diff(np.column_stack([np.zeros(len(p0)),cdf,np.ones(len(p0))]),axis=1)
        return np.column_stack([p0,(1-p0[:,None])*pos])

class PriceLikelihood:
    def __init__(self,interaction): self.interaction=interaction
    def augment(self,X,k,m):
        n=len(k); D=sparse.csr_matrix((np.ones(n),(np.arange(n),k)),shape=(n,8))[:,1:]
        blocks=[X,D]
        if self.interaction: blocks.append(D.multiply(m[:,None]))
        return sparse.hstack(blocks,format='csr')
    def fit(self,X,k,m,u,deadline):
        deadline_check(deadline); A=self.augment(X,k,m); n,d=A.shape
        self.dim=d
        penalty=np.full(d,.001); penalty[0]=0.
        if self.interaction: penalty[-7:]=.01
        ridge=Ridge(alpha=5.,fit_intercept=False,solver='lsqr').fit(A,u)
        resid=u-A@ridge.coef_
        scales=[np.log(np.clip(np.median(abs(resid[m==g]))/.7,.05,5)) for g in (0,1)]
        p=np.r_[ridge.coef_,scales]; nu=5.
        def fun(p):
            deadline_check(deadline); beta=p[:d]; s=p[d:]; r=u-A@beta; v2=np.exp(2*s[m])
            den=nu*v2+r*r
            loss=np.mean(s[m]+(nu+1)/2*np.log1p(r*r/(nu*v2)))+np.dot(penalty,beta*beta)
            gmu=-(nu+1)*r/den
            gb=(A.T@gmu)/n+2*penalty*beta
            gs=np.bincount(m,weights=1-(nu+1)*r*r/den,minlength=2)/n
            return float(loss),np.r_[gb,gs]
        err=check_gradient(fun,p,[0,X.shape[1]-1,X.shape[1],d-1,d,d+1])
        # Student-t IRLS majorizes the location loss. Solve the penalized
        # weighted least squares exactly, then minimize each scale separately.
        value,_=fun(p); converged=False
        reg=sparse.diags(2*n*penalty,format='csc')
        for iteration in range(1,501):
            beta,s=p[:d],p[d:]; r=u-A@beta
            w=(nu+1)/(nu*np.exp(2*s[m])+r*r)
            H=(A.T@A.multiply(w[:,None])).tocsc()+reg
            beta=spsolve(H,A.T@(w*u)); r=u-A@beta
            ns=[]
            for group in (0,1):
                rr=r[m==group]**2
                def sg(z): return float(np.mean(1-(nu+1)*rr/(nu*np.exp(2*z)+rr)))
                ns.append(-3. if sg(-3.)>=0 else 2. if sg(2.)<=0 else brentq(sg,-3.,2.))
            candidate=np.r_[beta,ns]; new,grad=fun(candidate)
            if not np.isfinite(new) or new>value+1e-8:
                raise RuntimeError(f'IRLS objective increased: {value} -> {new}')
            pg=grad.copy()
            for j in (d,d+1):
                if (candidate[j]<=-3.+1e-10 and pg[j]>0) or (candidate[j]>=2.-1e-10 and pg[j]<0): pg[j]=0.
            change=abs(value-new); p=candidate; value=new
            if abs(pg).max()<1e-5 or (change<1e-11 and abs(pg).max()<1e-4):
                converged=True; break
        if not converged: raise RuntimeError(f'IRLS failed; gradient={abs(pg).max()}')
        self.beta,self.scales=p[:d],p[d:]
        self.info=dict(iterations=iteration,objective=float(value),gradient_max=float(abs(pg).max()),
                       gradient_check=err,log_scales=self.scales.tolist(),success=converged)
        return self
    def locations(self,X,m):
        return np.column_stack([self.augment(X,np.full(len(m),k),m)@self.beta for k in range(8)])
    def logpdf(self,X,m,u):
        mu=self.locations(X,m); s=self.scales[m,None]; r=(u[:,None]-mu)*np.exp(-s); nu=5.
        const=gammaln((nu+1)/2)-gammaln(nu/2)-.5*np.log(nu*np.pi)
        return const-s-(nu+1)/2*np.log1p(r*r/nu)

def posterior(prior,loglike):
    lp=np.log(np.maximum(prior,1e-300))+loglike
    p=np.exp(lp-logsumexp(lp,axis=1,keepdims=True))
    assert np.isfinite(p).all() and np.max(abs(p.sum(axis=1)-1))<1e-10
    return p

def empirical_support(y,k):
    out=[]
    for j in range(8):
        vals,counts=np.unique(y[k==j],return_counts=True)
        assert len(vals)>0
        out.append((vals,np.cumsum(counts)/counts.sum()))
    return out

def median(p,support):
    cum=np.cumsum(p,axis=1); k=np.argmax(cum>=.5,axis=1); out=np.empty(len(p))
    for j,(values,cdf) in enumerate(support):
        ix=np.flatnonzero(k==j)
        if not len(ix): continue
        before=cum[ix,j-1] if j else np.zeros(len(ix))
        q=np.clip((.5-before)/np.maximum(p[ix,j],1e-300),0,1)
        out[ix]=values[np.minimum(np.searchsorted(cdf,q,side='left'),len(values)-1)]
    return out
