"""Supervised geography: learn the shape/location of city-specific concession regimes.
Fit only within each 4000-row outer reference, optimize penalized Bernoulli likelihood.
"""
from structural import *
from scipy.special import logsumexp
def raw_base(tr,q,C,D,M,Mq,N,Nq,kind):
    a,b,ca,cb=raw_design(tr,q)
    # include profiles of economic severity but not precomputed geographic predictions
    if kind=='profile':
        sel=np.r_[np.arange(11),np.arange(11,N.shape[1],6)]
        a=np.c_[a,M,N[:,sel],C[:,6:14],C[:,17:24]]
        b=np.c_[b,Mq,Nq[:,sel],D[:,6:14],D[:,17:24]]
    im=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)
    A=im.fit_transform(a);B=im.transform(b);sc=StandardScaler().fit(A);A=np.clip(sc.transform(A),-4,4);B=np.clip(sc.transform(B),-4,4)
    def basis(z,o):
        u=z[:,:20]
        k=[(0,1),(0,4),(1,4),(0,6),(4,6),(0,7),(0,8),(7,8),(7,9),(8,9),(7,10),(8,10),(9,10)]
        return np.c_[np.ones(len(z)),z,.7*np.maximum(u,0),.45*np.maximum(-u,0),.5*np.column_stack([z[:,i]*z[:,j] for i,j in k]),o]
    return basis(A,ca),basis(B,cb)
def geom(tr,q):
    ct=tr.city.to_numpy();cq=q.city.to_numpy(); cities=sorted(set(ct))
    ix=np.searchsorted(cities,ct);iq=np.searchsorted(cities,cq)
    A=tr[['lat','lon']].to_numpy(float);B=q[['lat','lon']].to_numpy(float)
    for j in range(len(cities)):
        i=ix==j;k=iq==j;mean=A[i].mean(0);sd=A[i].std(0)+1e-6
        A[i]=(A[i]-mean)/sd;B[k]=(B[k]-mean)/sd
    return A,B,ix,iq,len(cities)
def hotspot(A,B,tr,q,X,V,ix,iq,ncity,t,K,penalty,weight=1.):
    # Spatial bumps: amplitude shared vs private-flex-specific, learned centers + diagonal ellipses.
    a=A.shape[1];N=len(A)
    pf=(tr.seller_type.eq('private')&tr.price_firm.eq(0)).to_numpy(float)
    pq=(q.seller_type.eq('private')&q.price_firm.eq(0)).to_numpy(float)
    # Columns are [amp, amp_private_flex, center_x, center_y, log_sd_x, log_sd_y].
    W=np.where(pf==1,weight,1.);W/=W.mean()
    reg=np.ones(a);reg[0]=.015
    def calculate(w,X,V,ix,pf):
        b=w[:a];j=w[a:].reshape(ncity,K,6);P=j[ix]
        mu=P[:,:,2:4];ls=np.clip(P[:,:,4:6],-1.8,1.0)
        delta=(V[:,None,:]-mu);d=delta/np.exp(ls)
        kern=np.exp(-.5*(d*d).sum(2));amp=P[:,:,0]+P[:,:,1]*pf[:,None]
        return X@b+(amp*kern).sum(1),j,P,d,kern,amp,ls
    def fun(w):
        eta,j,P,d,kern,amp,ls=calculate(w,A,X,ix,pf)
        err=W*(expit(eta)-t)/N
        dj=np.zeros_like(j)
        dr=np.zeros_like(P);dr[:,:,0]=kern;dr[:,:,1]=kern*pf[:,None]
        dr[:,:,2:4]=amp[:,:,None]*kern[:,:,None]*d/np.exp(ls)
        dr[:,:,4:6]=amp[:,:,None]*kern[:,:,None]*d*d*((P[:,:,4:6]>-1.8)&(P[:,:,4:6]<1.0))
        np.add.at(dj,ix,dr*err[:,None,None])
        # center/scale regularization hierarchical shrinkage, regularize amplitude
        norm=np.array([.20,.20,.12,.12,.20,.20])
        j0=np.zeros_like(j);j0[:,:,4:6]=np.log(.65)
        d0=j-j0
        # bumps estimated from all reference ads, with shared shape prior across cities.
        val=np.mean(W*(np.logaddexp(0,eta)-t))+.022*(reg@w[:a]**2)+penalty*np.sum(norm*d0**2)/ncity
        grad=np.r_[A.T@err+.044*reg*w[:a],(dj+2*penalty*norm*d0/ncity).ravel()]
        return val,grad
    rng=np.random.default_rng(99)
    cand=[]
    for rep in range(2):
        w=np.zeros(a+ncity*K*6);w[0]=logit(np.clip(np.average(t,weights=W),.02,.98));j=w[a:].reshape(ncity,K,6)
        j[:,:,4:6]=np.log(.65)
        if rep==0:
            j[:,:,0]=.2;j[:,:,1]=.4
            if K==2:j[:,1,2]=.8;j[:,1,3]=-.7;j[:,1,0]=-.2;j[:,1,1]=-.4
        else:
            j[:,:,0:2]=rng.normal(0,.5,(ncity,K,2));j[:,:,2:4]=rng.normal(0,.5,(ncity,K,2))
        opt=minimize(fun,w,jac=True,method='L-BFGS-B',options={'maxiter':250,'ftol':1e-9,'maxls':30})
        cand.append(opt)
    fit=min(cand,key=lambda a:a.fun)
    return expit(calculate(fit.x,B,V,iq,pq)[0]),fit.fun
def run_hot(job):
    s,f=job;d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv];N,Nq,_,_=get_transfer(s,f,it,iv);G,Gq=get_geo(s,f,it,iv)
    y=tr.discount.to_numpy();yy=q.discount.to_numpy();out={};heads={};tails={}
    x,v,ix,iq,k=geom(tr,q)
    for name in ['raw','profile']:
        A,B=raw_base(tr,q,C,D,M,Mq,N,Nq,name)
        for K,pen in [(1,.04),(2,.04),(1,.012)]:
            z,_=hotspot(A,B,tr,q,x,v,ix,iq,k,y==0,K,pen)
            l,_=hotspot(A,B,tr,q,x,v,ix,iq,k,y<=.3,K,pen,weight=1.5)
            l=np.maximum(z,l);key=f'{name}_{K}_{pen}'
            heads[key]=(z,l);out['zero_'+key]=z;out['low_'+key]=l
    # Tail from profile model trained on same references.
    X,V,A,B,*_=design(tr,q,C,D,M,Mq,N,Nq,G,Gq,'rich')
    for kind in ['asinh','sqrt','log','raw']:tails[kind]=tail_glm(X,V,A,B,y,kind,.045)
    tails['q']=tail_quant(A,B,y)
    for name,(z,l) in heads.items():
        for k,F in tails.items():out[name+'__'+k]=combine(z,l,F)
    r=pd.read_csv(ROOT/f'deliverables/P98/oof_{s}.csv').set_index('idx').loc[iv]
    o=pd.DataFrame(dict(idx=iv,fold=f,y=yy,P98=r.P98.to_numpy(),**out))
    o.to_csv(ROOT/f'p99_work/hot_{s}_{f}.csv',index=False)
    print(s,f,'best',sorted((abs(yy-(.75*r.P98+.25*v)).mean(),k) for k,v in out.items() if '__' in k)[:3],flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as ex:list(ex.map(run_hot,[(s,f) for s in SEEDS for f in range(1,6)]))
