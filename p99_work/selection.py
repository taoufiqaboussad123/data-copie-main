"""P99 selection model: jointly explain continuous concession and structural zero.
Dependent latent Gaussian selection, not independent hurdle. Exact censored mass at 0.3.
"""
from tobit import *
from scipy.special import ndtri,ndtr,log_ndtr
from numpy.polynomial.legendre import leggauss
nodes,weights=leggauss(24);nodes=(nodes+1)/2;weights=weights/2
def atom(a,eta,rho):
    # P(Z<=a,W>0) with W=eta+rho Z+sqrt(1-rho²) noise, via 24-point integration.
    p=ndtr(a);u=np.clip(p[:,None]*nodes[None,:],1e-13,1-1e-13)
    z=ndtri(u)
    v=ndtr((eta[:,None]+rho[:,None]*z)/np.sqrt(1-rho[:,None]**2))
    return np.maximum(1e-14,p*(v@weights))
def phi(z):return np.exp(-.5*z*z)/np.sqrt(2*np.pi)
def make_gate(A,B,AA,BB,y,groups):
    # Strictly crossfit gate scores within the outer references, with group splits.
    r=np.zeros(len(y))
    def pred(i,V,W):
        m=LogisticRegression(C=.12,max_iter=300,solver='lbfgs').fit(A[i],y[i]>0)
        h=HistGradientBoostingClassifier(max_iter=125,max_leaf_nodes=13,min_samples_leaf=25,l2_regularization=10,learning_rate=.06,random_state=99).fit(AA[i],y[i]>0)
        return .65*m.predict_proba(V)[:,1]+.35*h.predict_proba(W)[:,1]
    for i,j in GroupKFold(4).split(A,groups=groups):r[j]=pred(i,A[j],AA[j])
    rq=pred(np.arange(len(y)),B,BB)
    return ndtri(np.clip(r,.005,.995)),ndtri(np.clip(rq,.005,.995))
def inv(z,kind):
    if kind=='raw':return z*5
    if kind=='asinh':return 4*np.sinh(z)
    if kind=='sqrt':return np.sign(z)*z*z
    return np.expm1(z)
def sel_fit(X,V,y,eta,eq,tr,q,kind,mode,lam):
    i=y>0;z=transform(y[i],kind);c=y[i]<=.3
    U=X[i];n=U.shape[1];hidx=[0,1,2,3,5,7,8,9,10,11,12,13]
    h=U[:,hidx];hq=V[:,hidx];k=h.shape[1]
    # Each seller/firm regime can have a different dependence, but share the prior.
    gr=tr.price_firm.to_numpy(int)*2+tr.seller_type.eq('dealer').to_numpy(int);gq=q.price_firm.to_numpy(int)*2+q.seller_type.eq('dealer').to_numpy(int)
    g=gr[i] if mode=='group' else np.zeros(i.sum(),int);gq=gq if mode=='group' else np.zeros(len(q),int);K=4 if mode=='group' else 1
    e=eta[i];th=transform(.35,kind);pen=np.ones(n);pen[0]=.01;pg=np.ones(k);pg[0]=.01
    def objective(w):
        beta=w[:n];gamma=w[n:n+k];theta=w[n+k:]
        rho=.93*np.tanh(theta[g]);s=np.sqrt(1-rho*rho)
        mu=U@beta;raw=h@gamma;sd=np.exp(np.clip(raw,-2.5,2.5))
        a=(th-mu)/sd;r=(z-mu)/sd;w0=(e+rho*r)/s
        lg=log_ndtr(w0);m=np.exp(np.clip(-.5*w0*w0-.5*np.log(2*np.pi)-lg,-40,30))
        loss=np.log(sd)+.5*r*r+.5*np.log(2*np.pi)-lg
        du=(-r+rho*m/s)/sd;ds=1-r*r+r*rho*m/s;dr=-m*(r+rho*e)/(s**3)
        if c.any():
            aa=a[c];ee=e[c];rr=rho[c];ss=s[c]
            P=atom(aa,ee,rr);density=phi(aa)*ndtr((ee+rr*aa)/ss)
            biv=np.exp(-(aa*aa+ee*ee+2*rr*aa*ee)/(2*ss*ss))/(2*np.pi*ss)
            loss[c]=-np.log(P)
            du[c]=density/(P*sd[c]);ds[c]=aa*density/P;dr[c]=biv/P
        ds*=((raw>-2.5)&(raw<2.5))
        grad=np.bincount(g,weights=dr*.93*(1-np.tanh(theta[g])**2),minlength=K)/len(z)
        return loss.mean()+lam*(pen@beta**2)+.08*(pg@gamma**2)+.008*np.sum(theta**2),np.r_[U.T@du/len(z)+2*lam*pen*beta,h.T@ds/len(z)+.16*pg*gamma,grad+.016*theta]
    init=np.zeros(n+k+K);init[0]=np.median(z);init[n]=np.log(max(.25,np.std(z)));init[n+k:]=.4
    opt=minimize(objective,init,jac=True,method='L-BFGS-B',options={'maxiter':400,'ftol':1e-10})
    beta=opt.x[:n];gamma=opt.x[n:n+k];theta=opt.x[n+k:]
    rho=.93*np.tanh(theta[gq]);mu=V@beta;sd=np.exp(np.clip(hq@gamma,-2.5,2.5));p0=ndtr(-eq)
    low=p0+atom((th-mu)/sd,eq,rho)
    l=np.full(len(V),.3);h=np.full(len(V),45.)
    # conditional CDF for observed Y including structural zero and censoring.
    for j in range(22):
        v=(l+h)/2;cdf=p0+atom((transform(v,kind)-mu)/sd,eq,rho)
        take=cdf>=.5;h=np.where(take,v,h);l=np.where(take,l,v)
    pred=np.where(p0>=.5,0,np.where(low>=.5,.3,(l+h)/2))
    return pred,low,theta,opt.success
def run(job):
    s,f=job;d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv];N,Nq,_,_=get_transfer(s,f,it,iv);G,Gq=get_geo(s,f,it,iv)
    y=tr.discount.to_numpy();yy=q.discount.to_numpy();out={}
    for name in ['raw','rich']:
        X,V,A,B,AA,BB,sa,sb=matrix(tr,q,C,D,M,Mq,N,Nq,G,Gq,name)
        eta,eq=make_gate(A,B,AA,BB,y,tr.seller_id)
        for kind in ['raw','asinh','sqrt']:
            for mode in ['shared','group']:
                for lam in [.02,.065]:
                    key=f'{name}_{kind}_{mode}_{lam}'
                    pred,low,theta,ok=sel_fit(X,V,y,eta,eq,tr,q,kind,mode,lam)
                    out[key]=pred;out['low_'+key]=low
                    if name=='rich' and lam==.02:print('rho',s,f,key,np.round(.93*np.tanh(theta),3),ok,flush=True)
    r=pd.read_csv(ROOT/f'deliverables/P98/oof_{s}.csv').set_index('idx').loc[iv];assert np.array_equal(r.id,q.id)
    o=pd.DataFrame(dict(idx=iv,fold=f,y=yy,P98=r.P98.to_numpy(),**out));o.to_csv(ROOT/f'p99_work/select_{s}_{f}.csv',index=False)
    print(s,f,'best',sorted((abs(yy-(.75*r.P98+.25*v)).mean(),k) for k,v in out.items() if not k.startswith('low_'))[:4],flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as ex:list(ex.map(run,[(s,f) for s in SEEDS for f in range(1,6)]))
