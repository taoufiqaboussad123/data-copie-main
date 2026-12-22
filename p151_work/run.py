"""Diagnostic discrimination of train vs unlabeled test, grouped by seller."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import importlib.util,json
R=Path(__file__).resolve().parents[1];D=R/'p151_work';O=R/'deliverables/P151'
s=importlib.util.spec_from_file_location('raw',R/'p135_work/run.py');p=importlib.util.module_from_spec(s);s.loader.exec_module(p)
import numpy as np,pandas as pd
from scipy.sparse import csr_matrix,hstack
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score,brier_score_loss
from sklearn.model_selection import StratifiedGroupKFold
a=pd.read_csv(R/'artifacts/data/train.csv',usecols=lambda c:c not in ['n_messages','id','discount']);b=pd.read_csv(R/'artifacts/data/test.csv',usecols=lambda c:c not in ['n_messages','id','discount'])
a['source']=0;b['source']=1;d=pd.concat([a,b],ignore_index=True);y=d.source.to_numpy();g=d.seller_id
X=d.drop(columns=['source','seller_id']);assert not {'seller_id','id','source','n_messages','discount'}&set(X)
def linear(t,q):
    cat=t.select_dtypes(include=['object','string']).columns.tolist();num=[k for k in t if k not in cat]
    def clean(d):
        v=d[num].astype(float).copy();v['price_mad']=np.log(np.maximum(1,np.where(v.price_mad<1000,1000*v.price_mad,v.price_mad)));v['km']=np.log1p(v.km);v['seller_n_ads']=np.log1p(v.seller_n_ads);v['desc_length']=np.log1p(v.desc_length);v['engine_l']=np.where(v.engine_l>10,v.engine_l/1000,v.engine_l)
        return v
    im=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True);A=im.fit_transform(clean(t));B=im.transform(clean(q));sc=StandardScaler().fit(A);A=np.clip(sc.transform(A),-4,4);B=np.clip(sc.transform(B),-4,4)
    enc=OneHotEncoder(min_frequency=15,max_categories=100,handle_unknown='infrequent_if_exist').fit(t[cat].fillna('NA').astype(str))
    def f(A,d):return hstack([csr_matrix(np.c_[A,.5*np.maximum(A,0),.5*np.minimum(A,0)]),enc.transform(d[cat].fillna('NA').astype(str))],format='csr')
    return f(A,t),f(B,q)
scores={k:np.full(len(X),np.nan) for k in ['linear','hgb']};fold=np.zeros(len(X),int);reg=[]
for k,(it,iv) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=151).split(X,y,g),1):
    assert not set(g.iloc[it])&set(g.iloc[iv]);fold[iv]=k
    tr,q=X.iloc[it],X.iloc[iv]
    A,B=linear(tr,q);m=LogisticRegression(C=.05,max_iter=400,solver='lbfgs').fit(A,y[it]);scores['linear'][iv]=m.predict_proba(B)[:,1]
    A,B,cat=p.designs(tr,q);m=HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=15,max_depth=4,min_samples_leaf=80,l2_regularization=15,learning_rate=.055,categorical_features=cat,early_stopping=False,random_state=151).fit(A,y[it]);scores['hgb'][iv]=m.predict_proba(B)[:,1]
    reg.append(dict(fold=k,n_train=int(len(it)),n_valid=int(len(iv)),n_source_test=int(y[iv].sum()),group_overlap=0))
assert all(np.isfinite(z).all() for z in scores.values())
out=pd.DataFrame(dict(row=np.arange(len(d)),source=y,fold=fold,seller_id=g,**scores));out.to_csv(O/'P151_MEMBERSHIP_OOF.csv',index=False)
rng=np.random.default_rng(151);rows=[]
segments={'all':np.ones(len(d),bool),'firm':d.price_firm.eq(1).to_numpy(),'flex':d.price_firm.eq(0).to_numpy(),'km_missing':d.km.isna().to_numpy(),'km_known':d.km.notna().to_numpy(),'dealer':d.seller_type.eq('dealer').to_numpy(),'private':d.seller_type.eq('private').to_numpy()}
for k,v in segments.items():
    x=out[v];gcodes,groups=pd.factorize(x.seller_id);ys=x.source.to_numpy()
    for m in scores:
        pred=x[m].to_numpy();auc=roc_auc_score(ys,pred);s=[]
        # Cluster bootstrap using integer multiplicities, no independence assumption for same sellers.
        for j in range(600):
            w=np.bincount(rng.integers(0,len(groups),len(groups)),minlength=len(groups))[gcodes]
            if w[ys==0].sum() and w[ys==1].sum():s.append(roc_auc_score(ys,pred,sample_weight=w))
        lo,hi=np.quantile(s,[.025,.975]);rows.append(dict(segment=k,model=m,n=len(x),n_train=int((ys==0).sum()),n_test=int((ys==1).sum()),auc=auc,ci_lo=lo,ci_hi=hi,brier=brier_score_loss(ys,pred)))
pd.DataFrame(rows).to_csv(O/'P151_AUC.csv',index=False)
# Marginal standardized differences, including missingness and frequencies.
z=[]
for c in X:
    if X[c].dtype.kind in 'iuf':
        u,v=a[c].dropna().astype(float),b[c].dropna().astype(float)
        if c in ['price_mad','km','seller_n_ads','desc_length']:
            if c=='price_mad':u=np.where(u<1000,u*1000,u);v=np.where(v<1000,v*1000,v)
            u=np.log1p(u);v=np.log1p(v)
        sd=np.sqrt((np.var(u)+np.var(v))/2)
        if sd>0:z.append(dict(feature=c,level='numeric',train=float(np.mean(u)),test=float(np.mean(v)),smd=float((np.mean(v)-np.mean(u))/sd)))
    else:
        for level in a[c].fillna('NA').value_counts().head(15).index:
            u=a[c].fillna('NA').eq(level).mean();v=b[c].fillna('NA').eq(level).mean();sd=np.sqrt((u*(1-u)+v*(1-v))/2)
            if sd>0:z.append(dict(feature=c,level=str(level),train=u,test=v,smd=(v-u)/sd))
    u=a[c].isna().mean();v=b[c].isna().mean();sd=np.sqrt((u*(1-u)+v*(1-v))/2)
    if sd>0:z.append(dict(feature=c,level='missing',train=u,test=v,smd=(v-u)/sd))
z=pd.DataFrame(z);z=z.iloc[np.argsort(-abs(z.smd.to_numpy()))];z.to_csv(O/'P151_SHIFT.csv',index=False)
(O/'P151_REGISTRY.json').write_text(json.dumps({'folds':reg,'shared_sellers':int(len(set(a.seller_id)&set(b.seller_id))),'train_sellers':int(a.seller_id.nunique()),'test_sellers':int(b.seller_id.nunique())},indent=2))
print(pd.DataFrame(rows).to_string(index=False));print(z.head(12).to_string(index=False))
