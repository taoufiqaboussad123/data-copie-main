"""P99 policy critic: learn expected normalized change in absolute loss for candidate actions.
The query action is chosen from the cost curve, not classification accuracy.
"""
from structural import *
from residual import proxies
from sklearn.ensemble import HistGradientBoostingRegressor
Q=np.array([.04,.08,.14,.22,.33,.45,.60,.8,1.0,1.35,1.8,2.4])
def base(C,D,M,Mq,N,Nq,G,Gq,tr,q,kind):
    sel=np.r_[np.arange(11),np.arange(11,N.shape[1],6),np.arange(12,N.shape[1],6),np.arange(13,N.shape[1],6)]
    if kind=='compact':
        return np.c_[C[:,:37],M,N[:,sel],G],np.c_[D[:,:37],Mq,Nq[:,sel],Gq]
    elif kind=='full':
        return np.c_[C,M,N,G],np.c_[D,Mq,Nq,Gq]
    else:
        a,b,ca,cb=raw_design(tr,q);return np.c_[C[:,:37],M,N[:,sel],G,a],np.c_[D[:,:37],Mq,Nq[:,sel],Gq,b]
def make_action(X,p,sign,style):
    if style=='tail':s=np.maximum(1.5,.5*(X[:,23]-X[:,17]))
    elif style=='rel':s=np.maximum(1.5,1+p)
    else:s=np.maximum(2,3+.45*p)
    d=s[:,None]*Q
    a=np.maximum(0,p[:,None]+sign*d)
    # include exact atoms as possible actions; duplicated boundary actions are OK.
    if sign<0:a=np.c_[a,np.minimum(p,.3),np.zeros(len(p))]
    ds=abs(a-p[:,None])
    return a,s,ds
def expand(X,p,a,s,d):
    n,k=a.shape
    return np.column_stack([np.repeat(X,k,axis=0),np.repeat(p,k),np.repeat(s,k),a.ravel(),d.ravel(),(d/s[:,None]).ravel(),np.log1p(d).ravel()])
def fit_side(X,y,p,V,pv,sign,style,model):
    a,s,d=make_action(X,p,sign,style);b,sq,dq=make_action(V,pv,sign,style)
    numer=abs(y[:,None]-a)-abs(y-p)[:,None]
    lab=np.divide(numer,d,out=np.zeros_like(d),where=d>1e-9)
    A=expand(X,p,a,s,d);B=expand(V,pv,b,sq,dq)
    weight=np.where(d>.001,np.sqrt(d+.15),0.0);weight/=weight.mean()
    if model=='small':nleaf=9;reg=18;nit=95
    else:nleaf=19;reg=10;nit=140
    # For either direction, the secant slope of a convex loss is increasing in distance.
    monotone=[0]*(X.shape[1]+3)+[1,1,1]
    m=HistGradientBoostingRegressor(loss='squared_error',max_iter=nit,max_leaf_nodes=nleaf,
      min_samples_leaf=100,l2_regularization=reg,learning_rate=.055,monotonic_cst=monotone,random_state=99)
    m.fit(A,lab.ravel(),sample_weight=weight.ravel())
    risk=np.clip(m.predict(B).reshape(b.shape),-1,1)
    return b,dq,risk
def fit_critic(C,D,M,Mq,N,Nq,G,Gq,tr,q,p,pv,r,kind,style,model,proxy):
    X,V=base(C,D,M,Mq,N,Nq,G,Gq,tr,q,kind)
    y=tr.discount.to_numpy();a=proxies(r,tr,p)[proxy]
    l=fit_side(X,y,a,V,pv,-1,style,model);h=fit_side(X,y,a,V,pv,1,style,model)
    B=np.c_[pv,l[0],h[0]];Dist=np.c_[np.zeros(len(pv)),l[1],h[1]];R=np.c_[np.zeros(len(pv)),l[2],h[2]]
    out={}
    for lam in [0,.03,.06,.10,.15]:
        cost=(R+lam)*Dist
        j=np.argmin(cost,axis=1);v=B[np.arange(len(pv)),j]
        out[lam]=v
    return out
def run_risk(job):
    s,f=job;d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv];N,Nq,_,_=get_transfer(s,f,it,iv);G,Gq=get_geo(s,f,it,iv)
    z=np.load(ROOT/f'p97_work/refpred_v2_calibrated_{s}_{f}.npz');assert np.array_equal(z['idx'],it);r={k:z[k] for k in z.files if k!='idx'}
    b=pd.read_csv(ROOT/f'deliverables/P98/oof_{s}.csv').set_index('idx').loc[iv];assert np.array_equal(q.id,b.id);y=q.discount.to_numpy();p98=b.P98.to_numpy();out={}
    for kind,style,model,proxy in [('compact','tail','small','proxy'),('compact','tail','large','proxy'),('compact','rel','small','proxy'),('compact','rel','large','proxy'),('raw','tail','small','proxy'),('compact','tail','small','surrogate'),('full','tail','small','proxy'),('compact','tail','small','strong')]:
        a=fit_critic(C,D,M,Mq,N,Nq,G,Gq,tr,q,p,p98,r,kind,style,model,proxy)
        for k,v in a.items():out[f'{kind}_{style}_{model}_{proxy}_{k}']=v
    o=pd.DataFrame(dict(idx=iv,fold=f,y=y,P98=p98,**out));o.to_csv(ROOT/f'p99_work/risk_{s}_{f}.csv',index=False)
    print(s,f,'P98',abs(y-p98).mean(),'best',sorted((abs(y-(.5*p98+.5*v)).mean(),k) for k,v in out.items())[:4],flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=5) as ex:list(ex.map(run_risk,[(s,f) for s in SEEDS for f in range(1,6)]))
