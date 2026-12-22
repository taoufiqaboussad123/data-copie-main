from market_cal import *
from sklearn.linear_model import LogisticRegression
from calibration import design
def hurdle(X,y,p,V,pv,anchors,weight=1.,focus=False):
    # Fit the zero/low hurdle and joint conditional positive-tail CDF separately.
    w=np.where(X[:,5]>.5,weight,1.)
    heads=[]
    for t in [y==0,y<=.3]:
        m=HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=13,min_samples_leaf=35,
                l2_regularization=12,learning_rate=.055,random_state=96).fit(X,t,sample_weight=w)
        a,b=design(X,X);mr=LogisticRegression(C=.4,max_iter=450,fit_intercept=False).fit(a,t,sample_weight=w)
        heads.append((m,mr))
    cut=CUTS[2:];r=len(cut);it=y>.3
    def xx(a,p):
        c=np.tile(cut,len(a));v=np.repeat(p,r)
        return np.column_stack([np.repeat(a,r,axis=0),c,np.log1p(c),c-v,np.log1p(c)-np.log1p(v)])
    W=np.repeat(w[it,None],r,axis=1)
    if focus:W*=.25+2*np.exp(-np.abs(np.log1p(p[it,None])-np.log1p(cut)[None,:])/.65)
    model=HistGradientBoostingClassifier(max_iter=145,max_leaf_nodes=19,min_samples_leaf=70,l2_regularization=15,
        learning_rate=.06,monotonic_cst=[0]*X.shape[1]+[1]*4,random_state=96)
    model.fit(xx(X[it],p[it]),(y[it,None]<=cut).ravel(),sample_weight=W.ravel()/W.mean())
    out={}
    for k,pa in anchors.items():
        da=V.copy();da[:,:3]=np.maximum(0,da[:,:3]+(pa-pv)[:,None]);_,b=design(X,da)
        pr=[]
        for m,mr in heads:pr.append(.65*m.predict_proba(da)[:,1]+.35*mr.predict_proba(b)[:,1])
        p0,low=pr[0],np.maximum(pr[0],pr[1])
        F=np.maximum.accumulate(model.predict_proba(xx(da,pa))[:,1].reshape(len(da),r),axis=1)
        F=np.column_stack([p0,low,low[:,None]+(1-low[:,None])*F])
        out[k]=median(np.array([np.interp(GRID,CUTS,v) for v in F]))
    return out
def pred_hurdle(C,y,p,D,pv,T4,P94,P95,M,Mq):
    X=np.column_stack([C,M]);V=np.column_stack([D,Mq])
    K=np.column_stack([C[:,:37],M]);Kq=np.column_stack([D[:,:37],Mq])
    aa={'mid':.5*(P94+T4),'P95':P95,'T4':T4,'mix95':.5*(P95+T4),'surr':pv}
    ans={}
    for name,x,v in [('full',X,V),('reduced',K,Kq)]:
        for w in [1.,3.]:
            for focus in [False,True] if w==1 else [False]:
                rr=hurdle(x,y,p,v,pv,aa,w,focus)
                for k,z in rr.items():ans[f'{name}_{w}_{int(focus)}_{k}']=z
    return ans
def run(job):
    s,f=job;d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,A,C,p,B,D,pv,y,T4=matrices_for(s,f,d)
    zz=[np.load(ROOT/f'p96_work/market_{s}_{f}_{k}.npz') for k in range(5)]
    ii=np.concatenate([z['iv'] for z in zz[:4]]);order=np.argsort(ii)
    assert np.array_equal(ii[order],it) and np.array_equal(zz[4]['iv'],iv)
    M=np.concatenate([z['M'] for z in zz[:4]])[order];Mq=zz[4]['M']
    ref=pd.read_csv(ROOT/f'deliverables/P95/oof_{s}.csv').set_index('idx').loc[iv]
    out=pred_hurdle(C,y,p,D,pv,T4,ref.P94.to_numpy(),ref.P95.to_numpy(),M,Mq)
    yv=d.discount.iloc[iv].to_numpy()
    pd.DataFrame(dict(idx=iv,fold=f,y=yv,P95=ref.P95.to_numpy(),P94=ref.P94.to_numpy(),**out)).to_csv(ROOT/f'p96_work/hurdle_{s}_{f}.csv',index=False)
    print(s,f,' '.join(f'{k}:{abs(yv-v).mean():.5f}' for k,v in out.items() if k.endswith('_mid')),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=5) as ex:list(ex.map(run,[(s,f) for s in (84471613,84471614) for f in range(1,6)]))
