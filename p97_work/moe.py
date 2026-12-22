"""P97: reference-fitted model routing. Outer target is never passed to predictions.
Mode raw: every inner expert fitted only on its inner reference training rows.
Mode calibrated: calibration experts use cached cross-fitted features of the other
reference rows; their features can depend on the inner held-out labels. Outer
scores remain clean, but inner scores only used to construct a gate, not as proof.
"""
from neural import *
from market_features import matrix as market_matrix
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor,cho_solve
from tail_specialist import fit_distribution
from market_models import ordcal,hurdle
from calibration import median
from kernel import kernels,fitcdf

def groupcode(df):
    return np.where(df.price_firm.to_numpy()==1,0,np.where(df.km.isna(),1,np.where(df.seller_type.eq('private'),2,3)))

def weighted_ord(X,y,V,cat,w,seed=97,leaves=13,epochs=95):
    cut=CUTS;r=len(cut)
    def expand(x):return np.column_stack([np.repeat(x,r,axis=0),np.tile(cut,len(x)),np.tile(np.log1p(cut),len(x))])
    model=HistGradientBoostingClassifier(max_iter=epochs,max_leaf_nodes=leaves,min_samples_leaf=55,
      learning_rate=.065,l2_regularization=15,categorical_features=cat+[False,False],
      monotonic_cst=[0]*X.shape[1]+[1,1],random_state=seed)
    model.fit(expand(X),(y[:,None]<=cut).ravel(),sample_weight=np.repeat(w,r))
    F=np.maximum.accumulate(model.predict_proba(expand(V))[:,1].reshape(len(V),r),axis=1)
    return med(F)

def raw_matrix(tr,q):
    A,B,cat=market_matrix(tr,q)
    def add(d):
        s=d.price_mad.to_numpy();k=d.km.to_numpy();x=np.exp(normalize(d))
        return np.column_stack([normalize(d),d.lat,d.lon,d.ad_hour,d.ad_weekday,d.title_length,
            s<1000,np.abs(x/1000-np.round(x/1000)),np.abs(k/500-np.round(k/500))])
    return np.column_stack([A,add(tr)]),np.column_stack([B,add(q)]),cat+[False]*9

def raw_experts(tr,q,C,config='all'):
    # Raw-only experts: no query-dependent label features in training. C is
    # used solely as a set of predictions already produced by the 3k reference.
    from scipy.special import ndtri
    y=tr.discount.to_numpy();g=groupcode(tr);h=groupcode(q);A,B,cat=raw_matrix(tr,q)
    n=len(q);out={'surrogate':C[:,0], 'dist':C[:,1],'direct':C[:,2]}
    def hgb_clf(i,w,V):
        mod=HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=11,min_samples_leaf=30,
                 learning_rate=.06,l2_regularization=12,categorical_features=cat,random_state=97)
        mod.fit(A,i,sample_weight=w);return mod.predict_proba(V)[:,1]
    def dist(w,V):
        zero=hgb_clf(y==0,w,V);low=np.maximum(zero,hgb_clf(y<=.3,w,V))
        i=y>.3;t=np.log(y[i]-.3)
        mod=HistGradientBoostingRegressor(loss='squared_error',max_iter=85,max_leaf_nodes=11,min_samples_leaf=25,
                   learning_rate=.06,l2_regularization=10,categorical_features=cat,random_state=97)
        mod.fit(A[i],t,sample_weight=w[i]);mu=mod.predict(V)
        # A robust constant tail scale avoids overfit from in-sample variance prediction.
        sd=max(.4,np.sqrt(np.average((t-mod.predict(A[i]))**2,weights=w[i])))
        tau=np.clip((.5-low)/np.maximum(1-low,1e-8),.005,.995)
        tail=.3+np.exp(np.clip(mu+sd*ndtri(tau),-10,5))
        return np.where(zero>=.5,0,np.where(low>=.5,.3,tail))
    globalp=dist(np.ones(len(y)),B);sp=globalp.copy();sp2=globalp.copy()
    for group in range(4):
        b=h==group
        if b.sum()==0:continue
        w=np.where(g==group,4.,1.);w/=w.mean()
        sp[b]=dist(w,B[b])
        mod=HistGradientBoostingRegressor(loss='absolute_error',max_iter=100,max_leaf_nodes=13,
           min_samples_leaf=24,learning_rate=.065,l2_regularization=12,categorical_features=cat,random_state=97)
        mod.fit(A,y,sample_weight=w);sp2[b]=mod.predict(B[b])
    out['raw_ordinal']=globalp;out['domain_ordinal']=sp;out['domain_lad']=np.maximum(0,sp2)
    out['zero']=np.zeros(n);out['atom']=np.full(n,.3)
    return out

def calibrated_experts(C,y,p,D,pv,M,Mq,tr,q,anchor=None):
    X=np.column_stack([C,M]);V=np.column_stack([D,Mq]);K=np.column_stack([C[:,:37],M]);Kq=np.column_stack([D[:,:37],Mq])
    if anchor is None:anchor=pv
    vv=V.copy();vv[:,:3]=np.maximum(0,vv[:,:3]+(anchor-pv)[:,None])
    out={'surrogate':pv,'dist':D[:,1],'direct':D[:,2]}
    out['ordinal']=ordcal(X,y,p,V,pv,anchor)
    
    out['param']=median(fit_distribution(X,y,p,V,pv,'log',weight=1.,lam=.06))
    out['param_missing']=median(fit_distribution(K,y,p,Kq,pv,'log',weight=6.,lam=.06))
    
    # Explicit segment specialists: group-weighted LAD; full data for partial pooling.
    tr_g=groupcode(tr);q_g=groupcode(q);spec=np.zeros(len(q))
    for g in range(4):
        b=q_g==g
        if not b.any():continue
        w=np.where(tr_g==g,5.,1.)
        mod=HistGradientBoostingRegressor(loss='absolute_error',max_iter=110,max_leaf_nodes=9,min_samples_leaf=30,
                 learning_rate=.055,l2_regularization=10,random_state=97)
        mod.fit(X,y-p,sample_weight=w/w.mean());spec[b]=np.maximum(0,anchor[b]+mod.predict(vv[b]))
    out['domain_lad']=spec
    # Geospatial kernel expert: pre-selected broad scale; no outer query y.
    kk=kernels(X,vv,tr,q,'geo')
    out['geo_kernel']=med(fitcdf(kk,y,.8,conditional=False))
    del kk
    out['zero']=np.zeros(len(q));out['atom']=np.full(len(q),.3)
    return out

def gate_features(d,C,M,preds):
    # Every gate feature is observable at query time. No true y / id / seller_id.
    v={'firm':d.price_firm.to_numpy(), 'dealer':d.seller_type.eq('dealer').to_numpy(float),'missing_km':d.km.isna().to_numpy(float),
    'age':2019-d.reg_year.to_numpy(float),'logprice':normalize(d),'logkm':np.nan_to_num(np.log1p(d.km.to_numpy()),nan=-1.),
    'engine':np.where(d.engine_l>10,d.engine_l/1000,d.engine_l),'n_photos':d.n_photos.to_numpy(),
    'service_yes':d.service_history.eq('oui').to_numpy(float),'service_no':d.service_history.eq('non').to_numpy(float),
    'surrogate':C[:,0], 'p0':C[:,14],'low':C[:,15],
    'market_relative':M[:,0],'net_relative':M[:,5],'propensity_missing':M[:,-1]}
    # Model disagreement is available on both inner and query cases.
    vals=np.column_stack(list(preds.values()));v['expert_spread']=vals[:,:-2].std(1)
    return pd.DataFrame(v)

def candidates(preds,kind):
    names=list(preds);X=np.column_stack(list(preds.values()))
    if kind=='raw':base=.5*preds['surrogate']+.25*preds['domain_ordinal']+.25*preds['raw_ordinal']
    else:base=.45*preds['surrogate']+.35*preds['ordinal']+.20*preds['param_missing']
    cols=[base];ns=['base']
    # Each action is a convex mixture of reference experts with a stable reference baseline.
    for k in names:
        for w in [.25,.5,.75,1.]:
            cols.append((1-w)*base+w*preds[k]);ns.append(f'base+{w:g}*{k}')
    for i,a in enumerate(names):
        for b in names[i+1:]:
            if a in ['zero','atom'] or b in ['zero','atom']:continue
            cols.append(.5*preds[a]+.5*preds[b]);ns.append(f'{a}+{b}')
    return np.column_stack(cols),ns

def train_tree(F,y,P,maxdepth=2,minleaf=350,penalty=.012,shrink=.10):
    cols=list(F);X=F.to_numpy(float);N=len(y);loss=abs(y[:,None]-P)
    thresholds={}
    for j in range(X.shape[1]):
        vals=X[:,j];fin=vals[np.isfinite(vals)]
        qs=np.unique(np.quantile(fin,[.15,.25,.35,.5,.65,.75,.85]))
        if len(np.unique(fin))<=4:qs=np.unique(fin)[:-1]
        thresholds[j]=qs
    def best(i,parent):
        # Favor the inherited mixture when differences are small.
        r=loss[i].mean(0)+shrink*np.mean(abs(P[i]-P[i,parent,None]),axis=0)
        k=int(np.argmin(r));return k,float(r[k]*len(i))
    def rec(i,dep,parent):
        k,_=best(i,parent);risk=float(loss[i,k].sum());node=dict(n=len(i),action=k,leaf=True,mean_loss=float(loss[i,k].mean()))
        if dep>=maxdepth or len(i)<2*minleaf:return node
        opt=None
        for j,qq in thresholds.items():
            for t in qq:
                mask=X[i,j]<=t;a=i[mask];b=i[~mask]
                if min(len(a),len(b))<minleaf:continue
                ka,la=best(a,k);kb,lb=best(b,k)
                if ka==k and kb==k:continue
                gain=(risk-la-lb)/N
                if opt is None or gain>opt[0]:opt=(gain,j,t,a,b)
        if opt is None or opt[0]<penalty:return node
        gain,j,t,a,b=opt
        node.update(leaf=False,feature=cols[j],threshold=float(t),gain=float(gain),left=rec(a,dep+1,k),right=rec(b,dep+1,k))
        return node
    return rec(np.arange(N),0,0)

def route(node,F,P):
    out=np.zeros(len(F));act=np.zeros(len(F),int)
    def rec(n,i):
        if n['leaf']:
            out[i]=P[i,n['action']];act[i]=n['action'];return
        mask=F[n['feature']].to_numpy()[i]<=n['threshold']
        rec(n['left'],i[mask]);rec(n['right'],i[~mask])
    rec(node,np.arange(len(F)));return out,act

def run(job):
    s,f,mode=job;d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d)
    tr,q=d.iloc[it],d.iloc[iv];ref=pd.read_csv(ROOT/f'deliverables/P96/oof_{s}.csv').set_index('idx').loc[iv]
    assert np.array_equal(ref.id,q.id) and np.allclose(ref.T4,T4)
    refpred={}
    # Reference gate training on 4 held-out seller-disjoint groups from original cache registry.
    idx_to_local=pd.Series(np.arange(len(it)),index=it)
    for j in range(4):
        a=np.load(ROOT/f'p95_work/features_{s}_{f}_{j}.npz')
        ia=idx_to_local.loc[a['it']].to_numpy();ib=idx_to_local.loc[a['iv']].to_numpy()
        assert not set(tr.seller_id.iloc[ia])&set(tr.seller_id.iloc[ib])
        if mode=='raw':r=raw_experts(tr.iloc[ia],tr.iloc[ib],C[ib])
        else:r=calibrated_experts(C[ia],tr.discount.iloc[ia].to_numpy(),p[ia],C[ib],p[ib],M[ia],M[ib],tr.iloc[ia],tr.iloc[ib])
        for k,v in r.items():refpred.setdefault(k,np.full(len(tr),np.nan))[ib]=v
    assert all(np.isfinite(v).all() for v in refpred.values())
    np.savez_compressed(ROOT/f'p97_work/refpred_v2_{mode}_{s}_{f}.npz',idx=it,**refpred)
    if mode=='raw':qp=raw_experts(tr,q,D)
    else:
        # identical external expert predictions were computed by the reference run;
        # reuse only their outputs (no outer labels), aligned by row index.
        prior=ROOT/f'p97_work/moe_calibrated_{s}_{f}.csv'
        if prior.exists():
            z=pd.read_csv(prior).set_index('idx').loc[iv]
            qp={k:z['expert_'+k].to_numpy() for k in refpred}
        else:qp=calibrated_experts(C,tr.discount.to_numpy(),p,D,pv,M,Mq,tr,q,anchor=.5*(T4+ref.P96.to_numpy()))
    A,names=candidates(refpred,mode);B,nn=candidates(qp,mode);assert names==nn
    Ft=gate_features(tr,C,M,refpred);Fq=gate_features(q,D,Mq,qp)
    out={'base':B[:,0]}
    trees={}
    for depth in [0,1,2,3]:
        for minleaf in ([400] if depth<2 else [300,500]):
            key=f'd{depth}_n{minleaf}'
            node=train_tree(Ft,tr.discount.to_numpy(),A,maxdepth=depth,minleaf=minleaf,penalty=.007 if depth>=2 else .01,shrink=.075)
            out[key],act=route(node,Fq,B);trees[key]={'tree':node,'actions':{names[i]:int((act==i).sum()) for i in np.unique(act)}}
    for k,v in qp.items():out['expert_'+k]=v
    ret=pd.DataFrame(dict(idx=iv,fold=f,y=q.discount.to_numpy(),P96=ref.P96.to_numpy(),**out))
    ret.to_csv(ROOT/f'p97_work/moe_v2_{mode}_{s}_{f}.csv',index=False)
    import json
    (ROOT/f'p97_work/tree_v2_{mode}_{s}_{f}.json').write_text(json.dumps({'actions':names,'variants':trees},indent=2))
    print(mode,s,f,'P96',abs(ret.y-ret.P96).mean(),'best',sorted(((k,abs(ret.y-(.75*ret.P96+.25*ret[k])).mean()) for k in out),key=lambda k:k[1])[:5],flush=True)

if __name__=='__main__':
    mode=sys.argv[-1] if sys.argv[-1] in ('raw','calibrated') else 'calibrated'
    jobs=[(s,f,mode) for s in [84471613,84471614] for f in range(1,6)]
    with ProcessPoolExecutor(max_workers=6 if mode=="calibrated" else 2) as ex:list(ex.map(run,jobs))
