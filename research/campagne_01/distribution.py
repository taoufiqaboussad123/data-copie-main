"""P2. Seuls les labels des sous-ensembles d'apprentissage sont accessibles aux ajustements."""
from .validation import (D,T,Y,protocols,partitions,normalized,features,prep_dense,HGB,HGB_PARAMS,
                         correction,cols,clock,save,np,pd,GroupKFold,KFold,sys)
from kit.research_four_hypotheses import price_model_features,lgb_frame
from lightgbm import LGBMRegressor,LGBMClassifier
from sklearn.linear_model import LogisticRegression
from scipy.special import logit

levels=np.array([0,.3,1,2,4,6,8,12,16,24,32,40])
def inner_splits(t,seed,grp,n):
    return list(GroupKFold(n).split(t,groups=t.seller_id) if grp else
                KFold(n,shuffle=True,random_state=seed).split(t))

def net(tr,va,seed,grp,n,*,affiche=False):
    # Aucune variable de prix affiché en entrée, aucun vendeur ou texte d'annonce.
    z,w=normalized(tr,'deux'),normalized(va,'deux')
    def physical(d):
        f=price_model_features(d)
        return f[[c for c in f if c in ('make','model','version','reg_year','km','engine_l','fiscal_power',
            'gearbox','fuel','body_type','color','seats','doors','origin','first_owner','service_history',
            'vehicle_age','log_km','km_per_year','age_x_log_km') or c.startswith('opt_')]]
    x,b=physical(z),physical(w)
    px=z.price_mad.to_numpy()
    sale=px if affiche else px*(1-z.discount.to_numpy()/100)
    oo=np.full(len(z),np.nan)
    external=[]
    for j,(a,h) in enumerate(inner_splits(z,seed,grp,n)):
        assert set(z.index[a]).isdisjoint(z.index[h]) and set(z.index[a]).isdisjoint(w.index)
        u,v,cats=lgb_frame(x.iloc[a],pd.concat([x.iloc[h],b]))
        m=LGBMRegressor(objective='regression_l1',n_estimators=320,num_leaves=18,
            learning_rate=.04,min_child_samples=25,reg_lambda=3,n_jobs=2,verbosity=-1,random_state=seed+j)
        wt=1/px[a]
        m.fit(u,sale[a],sample_weight=wt/wt.mean(),categorical_feature=cats)
        pred=m.predict(v)
        oo[h]=pred[:len(h)]
        external.append(pred[len(h):])
    assert np.isfinite(oo).all()
    est=np.mean(external,axis=0)
    return 100*(1-oo/px),100*(1-est/w.price_mad.to_numpy()),est

def binary(x,y,b,seed,firm=False):
    if len(np.unique(y))==1: return np.full(len(b),float(y[0]))
    model=LGBMClassifier(n_estimators=90 if not firm else 60,num_leaves=9 if not firm else 5,
        learning_rate=.055,min_child_samples=38,reg_lambda=5,verbosity=-1,n_jobs=1,random_state=seed)
    model.fit(x,y)
    return model.predict_proba(b)[:,1]

def cdf(a,y,b,seed):
    return np.column_stack([binary(a,y<=s,b,seed) for s in levels[:-1]])

def calibrate(a,y,b):
    def transform(z): return logit(np.clip(z,.0001,.9999)).reshape(-1,1)
    if np.unique(y).size==1: return np.full(len(b),float(y[0]))
    model=LogisticRegression(C=1,max_iter=300).fit(transform(a),y)
    return model.predict_proba(transform(b))[:,1]

def median(probs):
    # Réarrangement croissant des probabilités, inversion exacte sur les deux masses.
    f=np.column_stack([np.sort(probs,axis=1),np.ones(len(probs))])
    k=(f>=.5).argmax(axis=1)
    out=levels[k].copy()
    rows=np.where(k>=2)[0]
    j=k[rows]
    lo,hi=f[rows,j-1],f[rows,j]
    out[rows]=levels[j-1]+(levels[j]-levels[j-1])*(.5-lo)/(hi-lo)
    return out,f

def firm_exceptions(tr,va,seed,grp):
    a=tr.loc[tr.price_firm.eq(1)]
    b=va.loc[va.price_firm.eq(1)]
    # Sans variable apprise sur tout le pli, les imputations sont recalculées dans chaque sous-pli.
    def raw(d):
        x=normalized(d,'deux')
        return x[['seller_type','reg_year','km','engine_l','fiscal_power','price_mad','first_owner',
                  'origin','service_history','fuel','phone_verified','seller_n_ads','n_photos','desc_length']].assign(
                      absent=x.km.isna().astype(int))
    x,w=raw(a),raw(b)
    yt=a.discount.to_numpy()
    y=yt>0
    oo=np.full(len(a),np.nan)
    for j,(ia,ib) in enumerate(inner_splits(a,seed,grp,3)):
        aa,bb=prep_dense(x.iloc[ia],x.iloc[ib])
        oo[ib]=binary(aa,y[ia],bb,seed+j,True)
    aa,bb=prep_dense(x,w)
    proba=calibrate(oo,y,binary(aa,y,bb,seed,True))
    exceptions=np.zeros(len(b))
    for i in np.flatnonzero(proba>.5):
        pos=yt[y & (a.seller_type.to_numpy()==b.seller_type.iloc[i])]
        exceptions[i]=np.quantile(pos,1-.5/proba[i])
    return proba,exceptions

def fold_run(p,fold,i,v):
    seed,grp=protocols[p]
    tr,va=T.iloc[i],T.iloc[v]
    flex=tr.price_firm.eq(0).to_numpy()
    mv=va.price_firm.eq(0).to_numpy()
    ix=np.flatnonzero(flex)
    idx=inner_splits(tr.iloc[ix],seed+707+fold,grp,3)
    sub=[(ix[a],ix[b]) for a,b in idx]
    oo=np.full((len(tr),len(levels)-1),np.nan)
    parts=[]
    r={'idx':v}
    timing=dict(gap=0.,tx=0.,reg=0.,cdf=0.)
    for j,(aa,bb) in enumerate([(None,None)]+sub):
        outer=j==0
        train,valid=(tr,va) if outer else (tr.iloc[aa],tr.iloc[bb])
        y=train.discount.to_numpy()
        fitmask=train.price_firm.eq(0).to_numpy()
        rs=seed+100*fold if outer else seed+10000*fold+j-1
        start=clock()
        x,b=features(train,valid,'brut',rs,grp,not outer)
        timing['gap']+=clock()-start
        start=clock()
        ai,bi=prep_dense(x,b)
        probs=cdf(ai[fitmask],y[fitmask],bi,rs)
        if outer: raw=probs
        else: oo[bb]=probs
        timing['cdf']+=clock()-start
        start=clock()
        x['marge_nette'],b['marge_nette'],value=net(train,valid,rs+37,grp,5 if outer else 3)
        if outer:
            r['net_est']=value
            direct=np.clip(b.marge_nette.to_numpy(),0,100)
            direct[~mv]=0
            r['direct']=direct
            r['direct_sec']=clock()-start
        timing['tx']+=clock()-start
        start=clock()
        ai,bi=prep_dense(x,b)
        cfg=dict(HGB_PARAMS,random_state=seed+fold if outer else seed+fold*1000+j-1)
        model=HGB(**cfg).fit(ai[fitmask],y[fitmask])
        pred=np.maximum(0,model.predict(bi))
        if outer:
            pred[~mv]=0
            base=pred
            xv=b
            r['tx_base']=base
            r['tx_base_sec']=timing['gap']+timing['tx']+clock()-start
        else:
            meta=b[cols].copy()
            meta['base_oof_prediction']=pred
            meta.index=bb
            parts.append(meta)
        timing['reg']+=clock()-start
    start=clock()
    h=pd.concat(parts).sort_index()
    assert np.array_equal(h.index,ix) and np.isfinite(oo[ix]).all()
    r['transaction']=correction(h,xv,Y[i[ix]],base,seed+fold)
    r['transaction_sec']=timing['gap']+timing['tx']+timing['reg']+clock()-start
    start=clock()
    probs=np.column_stack([calibrate(oo[ix,k],Y[i[ix]]<=s,raw[:,k]) for k,s in enumerate(levels[:-1])])
    med,f=median(probs)
    med[~mv]=0
    r['distribution']=med
    r['cdf_values']=f
    r['distribution_sec']=timing['gap']+timing['cdf']+clock()-start
    start=clock()
    r['firm_p'],r['firm_pred']=firm_exceptions(tr,va,seed+fold,grp)
    r['firm_sec']=clock()-start
    r.update({'temps_'+k:z for k,z in timing.items()})
    return r

if __name__=='__main__':
    for p in sys.argv[1:]:
        for fold,(i,v) in enumerate(partitions(p),1):
            path=D/f'p2_{p}_{fold}.npz'
            if path.exists(): continue
            start=clock()
            r=fold_run(p,fold,i,v)
            r['elapsed']=clock()-start
            save(path,**r)
            print(p,fold,r['elapsed'],{k:np.abs(Y[v]-r[k]).mean() for k in ['direct','transaction','distribution']},flush=True)
