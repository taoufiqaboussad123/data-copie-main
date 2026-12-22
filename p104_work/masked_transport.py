"""P104 masked transport: estimate a mileage-free conditional law, share
information from known-km rows via cross-fitted missingness propensity.
Known mileage does NOT enter response features. It is used only to assess
sensitivity of transport weights to non-identifiable MNAR departures.
Natural missing labels train a separate shrunk residual head.
All features and propensity fitted on outer reference; seller groups excluded
inside propensity fitting, and comparator same-seller excluded.
"""
import os,sys,time
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for p in ['p99_work','p100_work','p101_work','p102_work','p103_work']:sys.path.insert(0,str(ROOT/p))
from structural import *
from market_graph import graph
from scipy.special import expit,log_ndtr,ndtr
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score
from scipy.stats import norm
CUT=np.r_[0.,.3,.6,1.,1.5,2.,3.,4.,5.,6.,8.,10.,12.,15.,18.,22.,28.,36.,45.]
def med(F):
    F=np.maximum.accumulate(F,axis=1)
    return np.array([0. if f[0]>=.5 else .3 if f[1]>=.5 else np.interp(.5,f[1:],CUT[1:]) for f in F])
def designs(tr,q,G,Gq):
    # Graph's static and price-conditioned blocks: remove direct km deviations.
    # No conditional-neighbor or local-neighbor block (depends on query mileage).
    cols=np.r_[np.arange(25),np.arange(75,100)]
    cols=cols[~np.isin(cols,[13,15,88,90])]
    a,b,ca,cb=raw_design(tr,q);c=[i for i in range(a.shape[1]) if i not in [1,2,3,6]]
    sa,sb,ga,gb,xy,xq=geo_basis(tr,q)
    imp=SimpleImputer(strategy='median',keep_empty_features=True,add_indicator=True)
    a=imp.fit_transform(np.c_[a[:,c],G[:,cols],ga]);b=imp.transform(np.c_[b[:,c],Gq[:,cols],gb]);sc=StandardScaler().fit(a)
    a=np.clip(sc.transform(a),-5,5);b=np.clip(sc.transform(b),-5,5)
    # Low-rank shared response + urban local field.
    def geo(d,xy,cities):
        v=np.c_[xy,np.exp(-cdist(xy,np.array([(x,y) for x in [-1.25,0,1.25] for y in [-1.25,0,1.25]]),'sqeuclidean')/1.0)]
        return np.concatenate([v*(d.city.to_numpy()==c)[:,None] for c in cities],axis=1)
    cities=sorted(tr.city.unique());s=geo(tr,xy,cities);t=geo(q,xq,cities)
    # compact propensity inputs (no row km, no target)
    U=np.c_[a,ca,xy];V=np.c_[b,cb,xq]
    # define missing regime via natural missingness, separate deviations (not input km);
    # high-dimensional missing response regularized strongly toward shared fit.
    def design(d,a,ca,s):
        flag=d.km.isna().to_numpy(float);age=np.clip((2019-d.reg_year.to_numpy(float)-9)/6,-3,3)
        dealer=d.seller_type.eq('dealer').to_numpy(float);firm=d.price_firm.to_numpy(float)
        L=np.c_[np.ones(len(d)),dealer,firm,age,age*dealer,age*firm,a[:,:25],
                a[:,25:50],.65*s]
        x=np.c_[np.ones(len(d)),a,ca*.7,s*.65,.55*np.maximum(a[:,:30],0),.45*np.minimum(a[:,:30],0),
                .65*L*flag[:,None],.35*a[:,:30]*(1-dealer)[:,None],.35*a[:,:30]*firm[:,None]]
        return x,L
    X,L=design(tr,a,ca,s);Q,Lq=design(q,b,cb,t)
    return X,Q,U,V,L,Lq
def propensity(tr,q,U,V):
    m=tr.km.isna().to_numpy();p=np.empty(len(tr))
    def fit(a,b):
        model=LogisticRegression(C=.08,max_iter=200).fit(U[a],m[a])
        return model.predict_proba(b)[:,1]
    for a,b in GroupKFold(4).split(U,groups=tr.seller_id):
        assert not set(tr.iloc[a].seller_id)&set(tr.iloc[b].seller_id)
        p[b]=fit(a,U[b])
    return p,fit(np.arange(len(tr)),V)
def weights(tr,p,G,mode):
    m=tr.km.isna().to_numpy();age=np.maximum(1,2019-tr.reg_year.to_numpy(float))
    # Known odometer deviation relative to price-conditioned graph median; no
    # missing row's hidden mileage is inferred from its target.
    dev=np.log1p(tr.km.to_numpy(float))-G[:,75+11];dev=np.clip(np.nan_to_num(dev),-1.5,1.5)
    ratio=np.clip(p/(1-p),.035,3.)
    ratio=ratio/max(np.mean(ratio[~m]),.01)
    if mode=='uniform':w=np.ones(len(tr))
    elif mode=='natural':w=np.where(m,5.,1.)
    elif mode=='missingonly':w=m.astype(float)
    else:
        tilt={'transport':0.,'high':.65,'low':-.65}[mode]
        w=np.where(m,3.,np.clip(ratio*np.exp(tilt*dev),.12,5.))
    return w
def ordinal(X,Q,y,w,lam=.025):
    # non-proportional cumulative logits with smooth threshold-varying slopes.
    h=np.log1p(CUT)/2;B=np.c_[np.ones(len(CUT)),h-1,(h-1)**2, CUT==0,CUT==.3]
    Y=(y[:,None]<=CUT).astype(float)
    W=w[:,None]*np.r_[1.5,1.5,np.ones(len(CUT)-2)][None,:];W=W/(W.sum())
    pen=np.ones((X.shape[1],B.shape[1]));pen[0]=.02;pen[:,1:]*=2.
    def obj(t):
        t=t.reshape(X.shape[1],B.shape[1]);eta=(X@t)@B.T;g=W*(expit(eta)-Y)
        return np.sum(W*(np.logaddexp(0,eta)-Y*eta))+lam*np.sum(pen*t*t),(X.T@(g@B)+2*lam*pen*t).ravel()
    opt=minimize(obj,np.zeros(X.shape[1]*B.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':250,'ftol':1e-9})
    return med(expit((Q@opt.x.reshape(X.shape[1],-1))@B.T))
def censored(X,Q,L,Lq,y,w,lam=.022,kind='raw'):
    z=y/5 if kind=='raw' else np.arcsinh(y/3);cut=CUT/5 if kind=='raw' else np.arcsinh(CUT/3);th=.35/5 if kind=='raw' else np.arcsinh(.35/3)
    w=w/w.sum();n=X.shape[1];h=L[:,:15];hq=Lq[:,:15];k=h.shape[1]
    zero=y==0;atom=(y>0)&(y<=.3);pen=np.ones(n);pen[0]=.02
    def obj(t):
        eta=X@t[:n];mu=X@t[n:2*n];raw=h@t[2*n:];sd=np.exp(np.clip(raw,-2.5,2.5));e=(z-mu)/sd;u=(th-mu)/sd
        lc=log_ndtr(u);mills=np.exp(np.clip(-.5*u*u-.5*np.log(2*np.pi)-lc,-40,30))
        loss=np.logaddexp(0,eta)-zero*eta+np.where(zero,0,np.where(atom,-lc,np.log(sd)+.5*e*e))
        gm=w*np.where(zero,0,np.where(atom,mills/sd,-e/sd));gs=w*np.where(zero,0,np.where(atom,u*mills,1-e*e))*((raw>-2.5)&(raw<2.5))
        val=w@loss+lam*(pen@t[:n]**2+pen@t[n:2*n]**2)+.06*np.sum(t[2*n:]**2)
        grad=np.r_[X.T@(w*(expit(eta)-zero))+2*lam*pen*t[:n],X.T@gm+2*lam*pen*t[n:2*n],h.T@gs+.12*t[2*n:]]
        return val,grad
    t=np.zeros(2*n+k);t[0]=logit(np.clip(np.average(zero,weights=w),.03,.97));t[n]=np.median(z[y>.3]);t[2*n]=np.log(max(.3,np.std(z[y>0])))
    opt=minimize(obj,t,jac=True,method='L-BFGS-B',options={'maxiter':240,'ftol':1e-9});t=opt.x
    p0=expit(Q@t[:n]);mu=Q@t[n:2*n];sd=np.exp(np.clip(hq@t[2*n:],-2.5,2.5))
    return med(np.c_[p0,p0[:,None]+(1-p0[:,None])*ndtr((cut[1:][None,:]-mu[:,None])/sd[:,None])])
def experts(tr,q,G,Gq):
    X,Q,U,V,L,Lq=designs(tr,q,G,Gq);p,pq=propensity(tr,q,U,V);y=tr.discount.to_numpy();m=tr.km.isna().to_numpy()
    out={}
    for mode in ['uniform','natural','transport','high','low','missingonly']:
        w=weights(tr,p,G,mode)
        out[mode+'_ord']=ordinal(X,Q,y,w)
        out[mode+'_cens']=censored(X,Q,L,Lq,y,w)
        if mode in ['natural','transport']:
            out[mode+'_asinh']=censored(X,Q,L,Lq,y,w,kind='asinh')
            v=np.c_[U,m];vq=np.c_[V,q.km.isna()]
            for dep in [15,31]:
                h=HistGradientBoostingRegressor(loss='quantile',quantile=.5,max_iter=180,max_leaf_nodes=dep,min_samples_leaf=25,l2_regularization=12,learning_rate=.055,random_state=104)
                h.fit(v,y,sample_weight=w);out[f'{mode}_hgb{dep}']=np.maximum(0,h.predict(vq))
    diag=dict(propensity_auc_oof=float(roc_auc_score(m,p)),n_missing=int(m.sum()),propensity_mean_missing=float(p[m].mean()),propensity_mean_known=float(p[~m].mean()))
    return out,diag,pq
def run(job):
    import json
    s,f=job;t=time.time();d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    z=np.load(ROOT/f'p103_work/graph_features_{s}_{f}.npz');it,iv=z['it'],z['iv'];tr,q=d.iloc[it],d.iloc[iv]
    G,Gq=z['G'],z['Gq']
    out,diag,pq=experts(tr,q,G,Gq)
    ref=pd.read_csv(ROOT/f'deliverables/P103/oof_{s}.csv').set_index('idx').loc[iv];assert np.array_equal(ref.id,q.id)
    res=pd.DataFrame(dict(idx=iv,fold=f,y=q.discount.to_numpy(),P103=ref.INDUCTIVE.to_numpy(),P103T=ref.TRANSDUCTIVE.to_numpy(),propensity=pq,**out))
    res.to_csv(ROOT/f'p104_work/masked_{s}_{f}.csv',index=False)
    (ROOT/f'p104_work/masked_{s}_{f}.json').write_text(json.dumps(diag,indent=2))
    i=q.km.isna().to_numpy();print(s,f,round(time.time()-t,1),diag,'missing',float(abs(res.y[i]-res.P103[i]).mean()),sorted((float(abs(res.y[i]-(.7*res.P103[i]+.3*v[i])).mean()),k) for k,v in out.items())[:5],flush=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true');a=p.parse_args()
    jobs=[(s,f) for s in SEEDS for f in range(1,6)]
    jobs=[jobs[0],jobs[5]] if a.pilot else [j for j in jobs if not (ROOT/f'p104_work/masked_{j[0]}_{j[1]}.csv').exists()]
    with ProcessPoolExecutor(max_workers=3) as ex:list(ex.map(run,jobs))
