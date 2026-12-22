"""Kernel distribution regression using reference OOF economic profiles; no query labels."""
from neural import *
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor,cho_solve
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer

def std(a,b):
    m=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True);a=m.fit_transform(a);b=m.transform(b)
    sc=StandardScaler();return np.clip(sc.fit_transform(a),-3.5,3.5),np.clip(sc.transform(b),-3.5,3.5)

def kernels(X,V,tr,q,style):
    # Group-wise distances give each semantic block a comparable influence.
    C=X[:,:68];D=V[:,:68]
    groups=[([0,1,2,14,15]+list(range(16,23)),.25),([3,4,5,6,7,12],.27),
        (list(range(8,12))+list(range(23,37)),.19),(list(range(37,68)),.15),(list(range(68,X.shape[1])),.14)]
    a,b=std(X,V)
    aq=np.vstack([a,b]);n=len(X);N=len(aq)
    def kdist(ix):
        if not ix:return np.zeros((N,n),dtype=np.float32)
        ds=cdist(aq[:,ix],a[:,ix],'sqeuclidean').astype(np.float32)/len(ix)
        return ds
    dist=sum(w*kdist(ix) for ix,w in groups)
    # Multiple length scales, including additive group kernels.
    K=.42*np.exp(-dist/.7)+.30*np.exp(-dist/2.5)+.13*np.exp(-dist/.22)
    for ix,w in groups:
        K+=.15*w*np.exp(-kdist(ix)/.7)
    # Firm, dealer and missing mileage differences influence borrowing; no grouping by seller ID.
    reg=np.vstack([C[:,3:6],D[:,3:6]])
    diff=cdist(reg,reg[:n],'cityblock').astype(np.float32)
    R=np.exp(-diff*1.2)
    K*=.55+.45*R
    if style!='core':
        ra,rb,ca,cb=raw(tr,q);ra,rb=std(ra,rb);u=np.vstack([ra,rb])
        nraw=ra.shape[1]
        d=cdist(u,ra,'sqeuclidean').astype(np.float32)/nraw
        cats=np.vstack([ca,cb]);ds=cdist(cats,ca,'sqeuclidean').astype(np.float32)/9
        K=.67*K+.12*np.exp(-d/.5)*R+.09*np.exp(-ds/1.5)*np.exp(-dist/1.4)*(.5+.5*R)
        city=np.r_[tr.city.to_numpy(),q.city.to_numpy()]
        xy=np.vstack([tr[['lat','lon']].to_numpy(),q[['lat','lon']].to_numpy()])
        geo=cdist(xy,xy[:n],'sqeuclidean').astype(np.float32)
        geo=np.exp(-geo/(2*.008**2))*.4+np.exp(-geo/(2*.02**2))*.6
        geo*=city[:,None]==city[None,:n]
        K+=.12*geo*(.25+.75*R)*np.exp(-dist/1.5)
        if style=='geo':
            K=.7*K+.3*geo*(.2+.8*R)
    return K

def fitcdf(K,y,lam,conditional=False,weights=None):
    n=len(y);trK=K[:n];qK=K[n:];rr=np.ones(n) if weights is None else weights
    Z=(y[:,None]<=CUTS).astype(np.float64)
    def solve(i,z,l):
        ix=np.flatnonzero(i);base=np.average(z,axis=0,weights=rr[ix]);k=trK[np.ix_(ix,ix)].copy()
        k.flat[::len(ix)+1]+=l/rr[ix]
        return base+qK[:,ix]@cho_solve(cho_factor(k,lower=True,check_finite=False),z-base,check_finite=False)
    if not conditional: F=solve(np.ones(n,bool),Z,lam)
    else:
        low=solve(np.ones(n,bool),Z[:,:2],lam)
        low=np.maximum.accumulate(np.clip(low,0,1),axis=1)
        tail=y>.3
        ft=solve(tail,Z[tail,2:],lam)
        F=np.column_stack([low,low[:,1,None]+(1-low[:,1,None])*ft])
    return np.maximum.accumulate(np.clip(F,0,1),axis=1)

def pred_kernel(C,y,p,D,pv,T4,P96,M,Mq,tr,q):
    X=np.column_stack([C,M]);V=np.column_stack([D,Mq]);out={}
    # Two query anchors plus unshifted inputs, trained only on reference target.
    for anchor_name,anchor in [('raw',pv),('mix',.5*(T4+P96))]:
        v=V.copy();v[:,:3]=np.maximum(0,v[:,:3]+(anchor-pv)[:,None])
        for style in ['core','rich','geo']:
            K=kernels(X,v,tr,q,style)
            for lam in [.20,.8,2.5]:
                for cond in [False,True]:
                    F=fitcdf(K,y,lam,conditional=cond)
                    out[f'{style}_{anchor_name}_{lam}_{int(cond)}']=med(F)
                    if cond and lam in [.8,2.5]:
                        w=np.where(tr.km.isna(),3.,1.)
                        F=fitcdf(K,y,lam,conditional=True,weights=w)
                        out[f'{style}_{anchor_name}_{lam}_tail']=med(F)
            del K
    return out

def run(job):
    s,f=job;d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d)
    tr,q=d.iloc[it],d.iloc[iv];ref=pd.read_csv(ROOT/f'deliverables/P96/oof_{s}.csv').set_index('idx').loc[iv]
    assert np.array_equal(ref.id,q.id) and np.allclose(ref.T4,T4)
    r=pred_kernel(C,tr.discount.to_numpy(),p,D,pv,T4,ref.P96.to_numpy(),M,Mq,tr,q)
    out=pd.DataFrame(dict(idx=iv,fold=f,y=q.discount.to_numpy(),P96=ref.P96.to_numpy(),**r))
    out.to_csv(ROOT/f'p97_work/kernel_{s}_{f}.csv',index=False)
    g={k:np.mean(abs(out.y-(.75*out.P96+.25*out[k]))) for k in r}
    print(s,f,'P96',abs(out.y-out.P96).mean(),'best',sorted(g.items(),key=lambda a:a[1])[:5],flush=True)
if __name__=='__main__':
    jobs=[(s,f) for s in [84471613,84471614] for f in range(1,6)]
    with ProcessPoolExecutor(max_workers=4) as ex:list(ex.map(run,jobs))
