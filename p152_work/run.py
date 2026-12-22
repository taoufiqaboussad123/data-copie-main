"""Auxiliary-target predictability audit with strict exclusion of tautological inputs."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import json
R=Path(__file__).resolve().parents[1];O=R/'deliverables/P152'
import numpy as np,pandas as pd
from scipy.sparse import csr_matrix,hstack
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from concurrent.futures import ProcessPoolExecutor
D=pd.read_csv(R/'artifacts/data/train.csv',usecols=lambda c:c not in ['n_messages','discount'])
OP=[c for c in D if c.startswith('opt_')]
MISS=['km','version','color','body_type','fuel','seats','doors','service_history']
Y=pd.concat([D[OP].astype(float),D[MISS].isna().astype(float).add_prefix('missing_'),D[['phone_verified','first_owner']].astype(float),D.service_history.eq('oui').astype(float).rename('service_yes')],axis=1)
CATS=['make','model','gearbox','origin','city']
NAMES=['reg_year','engine_l','fiscal_power','price_mad','price_firm','first_owner','lat','lon','post_month','ad_weekday','ad_hour','seller_n_ads','seller_since_months','seller_type']
NAMES.remove('first_owner')
assert not (set(MISS)|set(OP)|{'first_owner','phone_verified','seller_id','id','discount','n_messages'})&set(NAMES+CATS)
def design(t,q):
    def numeric(d):
        p=d.price_mad.to_numpy(float)
        return np.c_[2019-d.reg_year,np.where(d.engine_l>10,d.engine_l/1000,d.engine_l),d.fiscal_power,np.log(np.maximum(1,np.where(p<1000,p*1000,p))),d.price_firm,d.seller_type.eq('dealer'),np.log1p(d.seller_n_ads),d.seller_since_months,d.post_month,d.ad_weekday,d.ad_hour,d.lat,d.lon]
    def cats(d):
        c=d[CATS].fillna('NA').astype(str).copy();c['model']=c.make+'|'+c.model;return c
    a,b=numeric(t),numeric(q);im=SimpleImputer(strategy='median',keep_empty_features=True).fit(a);a=im.transform(a);b=im.transform(b);sc=StandardScaler().fit(a);a=np.clip(sc.transform(a),-4,4);b=np.clip(sc.transform(b),-4,4)
    ca,cb=cats(t),cats(q);enc=OneHotEncoder(min_frequency=15,max_categories=100,handle_unknown='infrequent_if_exist').fit(ca)
    def sparse(x,c):return hstack([csr_matrix(np.c_[x,.5*np.maximum(x,0),.5*np.minimum(x,0)]),enc.transform(c)],format='csr')
    A,B=sparse(a,ca),sparse(b,cb)
    cidx=[]
    for k in CATS:
        levels=ca[k].value_counts();mp={v:i+1 for i,v in enumerate(levels[levels>=12].index[:100])};a=np.c_[a,ca[k].map(mp).fillna(0)];b=np.c_[b,cb[k].map(mp).fillna(0)];cidx.append(a.shape[1]-1)
    return A,B,a,b,cidx
def job(f):
    with np.load(R/f'p106_work/group_cdf_{f}.npz') as z:it,iv=z['it'],z['iv']
    t,q=D.iloc[it],D.iloc[iv];assert not set(t.seller_id)&set(q.seller_id)
    A,B,a,b,ci=design(t[NAMES+CATS],q[NAMES+CATS]);u,v=Y.iloc[it].to_numpy(),Y.iloc[iv].to_numpy()
    prior=np.broadcast_to(u.mean(0),v.shape).copy();P=prior.copy();H=prior.copy()
    for j in range(u.shape[1]):
        if np.bincount(u[:,j].astype(int),minlength=2).min()<15:continue
        m=LogisticRegression(C=.02,max_iter=300,solver='lbfgs').fit(A,u[:,j]);P[:,j]=m.predict_proba(B)[:,1]
        h=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=7,max_depth=3,min_samples_leaf=80,learning_rate=.06,l2_regularization=15,categorical_features=ci,early_stopping=False,random_state=152).fit(a,u[:,j]);H[:,j]=h.predict_proba(b)[:,1]
    np.savez_compressed(R/f'p152_work/aux_{f}.npz',it=it,iv=iv,targets=np.array(Y.columns.tolist()),y=v,prior=prior,linear=P,hgb=H)
    print(f,[(m,float(np.mean((p[:,:len(OP)]-v[:,:len(OP)])**2)),float(np.mean((p[:,len(OP):]-v[:,len(OP):])**2))) for m,p in [('prior',prior),('linear',P),('hgb',H)]],flush=True)
    return iv,v,prior,P,H
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as ex:ls=list(ex.map(job,range(1,6)))
    ix=np.concatenate([z[0] for z in ls]);assert len(ix)==len(D) and len(np.unique(ix))==len(D)
    V,prior,P,H=[np.concatenate([z[j] for z in ls]) for j in range(1,5)]
    rows=[]
    for label,I in [('equipment',np.arange(len(OP))),('reporting',np.arange(len(OP),V.shape[1])),*[(c,np.array([j])) for j,c in enumerate(Y.columns)]]:
        for k,X in [('linear',P),('hgb',H)]:
            e=(X[:,I]-V[:,I])**2;l=(prior[:,I]-V[:,I])**2;skill=1-e.mean()/l.mean() if l.mean()>0 else np.nan
            au=[roc_auc_score(V[:,i],X[:,i]) for i in I if len(np.unique(V[:,i]))==2]
            rows.append(dict(target=label,model=k,n=len(V),n_targets=len(I),brier=e.mean(),prior_brier=l.mean(),skill=skill,mean_auc=np.mean(au)))
    result=pd.DataFrame(rows);result.to_csv(O/'P152_RESULTS.csv',index=False)
    print(result.head(4).to_string(index=False))
