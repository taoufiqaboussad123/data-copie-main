from p95_core import *
from calibration import design,logitprobs,param_cdf,ordinal_cdf
from scipy.optimize import minimize
from scipy.special import ndtr,log_ndtr,expit
from sklearn.linear_model import LogisticRegression
from scipy.stats import norm

def transform(z,k):
    if k=='identity':return z/10
    if k=='sqrt':return np.sqrt(z)/3
    if k=='asinh':return np.arcsinh(z/3)
    return np.log(np.maximum(z,1e-6))
def fit_distribution(A,y,p,B,pv,kind,weight=1.,lam=.06):
    # Fit on all OOF reference rows, with partial pooling by km regime; only weights depend on known km.
    a,b=design(A,B);w=np.where(A[:,5]>0,weight,1.);w=w/w.mean()
    probs=[]
    for tar in [y==0,y<=.3]:
        m=LogisticRegression(C=.4,max_iter=500,fit_intercept=False).fit(a,tar,sample_weight=w)
        probs.append(m.predict_proba(b)[:,1])
    p0,low=probs[0],np.maximum(*probs)
    it=y>.3;z=transform(y[it]-.3,kind);u=a[it];ww=w[it];ww/=ww.mean()
    off=transform(p[it]+.7,kind);offv=transform(pv+.7,kind)
    ix=[0,1,4,5,6,7,8,13,14,15,16,17,20,21,22,23,24,25,26,27,28,29]
    ix=[j for j in ix if j<a.shape[1]];v=u[:,ix];vq=b[:,ix];n=u.shape[1];m=v.shape[1]
    pe=np.ones(n);pe[0]=.02;pg=np.ones(m);pg[0]=.02
    def fg(theta):
        beta=theta[:n];gam=theta[n:];mu=off+u@beta;raw=v@gam;ls=np.clip(raw,-3,2);sd=np.exp(ls);r=(z-mu)/sd
        if kind=='log':
            extra=np.zeros(len(z));mills=extra;aa=extra
        else:
            aa=mu/sd;extra=log_ndtr(aa);mills=np.exp(np.minimum(50,-.5*aa*aa-.5*np.log(2*np.pi)-extra))
        val=np.mean(ww*(ls+.5*r*r+extra))+lam*(pe@beta**2)+.10*(pg@gam**2)
        gm=ww*(-r+mills)/sd;gs=ww*(1-r*r-aa*mills)*((raw>-3)&(raw<2))
        return val,np.r_[u.T@gm/len(z)+2*lam*pe*beta,v.T@gs/len(z)+.2*pg*gam]
    w0=np.zeros(n+m);w0[0]=np.median(z-off);w0[n]=np.log(max(.15,np.std(z-off)))
    opt=minimize(fg,w0,jac=True,method='L-BFGS-B',options={'maxiter':450,'ftol':1e-10})
    mu=offv+b@opt.x[:n];sd=np.exp(np.clip(vq@opt.x[n:],-3,2))
    Z=transform(GRID[2:]-.3,kind)[None,:]
    if kind=='log':F=ndtr((Z-mu[:,None])/sd[:,None])
    else:
        P=ndtr(-mu/sd);F=(ndtr((Z-mu[:,None])/sd[:,None])-P[:,None])/np.maximum(1-P[:,None],1e-10)
    F=np.maximum.accumulate(np.clip(F,0,1),axis=1)
    return np.column_stack([p0,low,low[:,None]+(1-low[:,None])*F])

