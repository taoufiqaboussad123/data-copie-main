"""P98 reference-only geo density features and conditional median estimation."""
from calibrate_transfer import *
from sklearn.linear_model import LogisticRegression
def get_geo(s,f,it,iv):
    zz=[np.load(ROOT/f'p98_work/geo_{s}_{f}_{k}.npz') for k in range(5)]
    ii=np.concatenate([z['iv'] for z in zz[:4]]);o=np.argsort(ii)
    assert np.array_equal(ii[o],it) and np.array_equal(zz[4]['iv'],iv)
    return np.concatenate([z['G'] for z in zz[:4]])[o],zz[4]['G']
def atom_heads(X,y,V,private,query_private,F,mode):
    W=np.where(private,3.,1.)
    imp=SimpleImputer(strategy='median',keep_empty_features=True)
    a=imp.fit_transform(X);b=imp.transform(V);ss=StandardScaler().fit(a);a=np.clip(ss.transform(a),-4,4);b=np.clip(ss.transform(b),-4,4)
    z=(y==0);p=(y<=.3)
    def fit(t,i):
        if mode=='log':
            m=LogisticRegression(C=.035,max_iter=350).fit(a[i],t[i],sample_weight=W[i]);return m.predict_proba(b)[:,1]
        m=HistGradientBoostingClassifier(max_iter=95,max_leaf_nodes=11,min_samples_leaf=35,l2_regularization=12,learning_rate=.055,random_state=98).fit(X[i],t[i],sample_weight=W[i]);return m.predict_proba(V)[:,1]
    i=np.ones(len(y),bool);p0=fit(z,i);p1=fit(p,i);a1=fit(p,(y>0)&private)
    p1=np.where(query_private,p0+(1-p0)*a1,np.maximum(p0,p1))
    tail=np.clip((F-F[:,1,None])/np.maximum(1e-5,1-F[:,1,None]),0,1);out=p1[:,None]+(1-p1[:,None])*tail
    out[:,0]=p0;out[:,1]=p1
    return median(out)
def predicts(C,y,p,D,pv,T4,P97,M,Mq,N,Nq,G,Gq,private,query_private):
    anchor=.5*(T4+P97);sel=np.r_[np.arange(11),np.arange(11,N.shape[1],6),np.arange(12,N.shape[1],6),np.arange(13,N.shape[1],6)]
    R=np.column_stack([C[:,:37],M,G]);Q=np.column_stack([D[:,:37],Mq,Gq]);S=np.column_stack([R,N[:,sel]]);Sq=np.column_stack([Q,Nq[:,sel]])
    out={}
    for k,X,V in [('geo',R,Q),('geo_econ',S,Sq),('geo_full',np.column_stack([C,M,G]),np.column_stack([D,Mq,Gq]))]:
        if k!='geo_full':
            F=fit_distribution(X,y,p,V,pv,'log',weight=1.,lam=.075)
            out[k+'_log']=median(F)
            for mode in ['log','hgb']:out[k+'_atom_'+mode]=atom_heads(X,y,V,private,query_private,F,mode)
        for w in [1.,4.]:out[k+'_ord_'+str(w)]=weight_ord(X,y,p,V,pv,anchor,w)
    return out
def run_geo(job):
    s,f=job;d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv]
    N,Nq,_,_=get_transfer(s,f,it,iv);G,Gq=get_geo(s,f,it,iv)
    b=pd.read_csv(ROOT/f'deliverables/P97/oof_{s}.csv').set_index('idx').loc[iv]
    assert np.array_equal(b.id,q.id) and np.array_equal(b.y,q.discount)
    mask=lambda a:(a.seller_type.eq('private')&a.price_firm.eq(0)).to_numpy()
    r=predicts(C,tr.discount.to_numpy(),p,D,pv,T4,b.P97.to_numpy(),M,Mq,N,Nq,G,Gq,mask(tr),mask(q))
    o=pd.DataFrame(dict(idx=iv,fold=f,y=q.discount.to_numpy(),P97=b.P97.to_numpy(),**r));o.to_csv(ROOT/f'p98_work/geocal_{s}_{f}.csv',index=False)
    print(s,f,'geo',sorted((abs(o.y-(.75*o.P97+.25*v)).mean(),k) for k,v in r.items())[:3],flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=5) as ex:list(ex.map(run_geo,[(s,f) for s in [84471613,84471614] for f in range(1,6)]))
