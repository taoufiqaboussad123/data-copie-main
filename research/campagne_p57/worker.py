"""P57 : un pli externe et ses deux classifieurs."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'

from pathlib import Path
import hashlib
import json
import sys
import time
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import KFold, GroupKFold, GroupShuffleSplit
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from research.campagne_p53.run import s11_predict
from research.campagne_p55.run import price_reference, log_price, SHA, ROOT

OUT=Path(__file__).resolve().parent
EPS=1e-6
GROUPS={
    's11':['s11'], 'prix':['log_price','price_gap'],
    'vehicule':['year','km_log','engine','power','seats','doors','first_owner'],
    'categorie':['make','model','fuel','gearbox','body_type','color','origin','service_history'],
    'vendeur':['seller_type','seller_n_ads','seller_since_months','phone_verified'],
    'annonce':['price_firm','n_photos','title_length','desc_length','options'],
    'geographie':['city','lat','lon'], 'temps':['post_month','ad_weekday','ad_hour'],
    'manquants':['missing_count','km_missing','version_missing','color_missing','service_missing']}


def features(d,fit,base):
    gap=price_reference(fit,[d])[0]
    x=pd.DataFrame(index=np.arange(len(d)))
    x['s11']=base; x['log_price']=log_price(d); x['price_gap']=gap
    x['year']=d.reg_year.to_numpy(); x['km_log']=np.log1p(d.km.clip(lower=0).to_numpy())
    x['engine']=d.engine_l.where(d.engine_l<=10,d.engine_l/1000).to_numpy()
    for c in ('seats','doors','first_owner','seller_n_ads','seller_since_months','phone_verified',
              'price_firm','n_photos','title_length','desc_length','lat','lon','post_month','ad_weekday','ad_hour'):
        x[c]=d[c].to_numpy()
    x['power']=d.fiscal_power.to_numpy()
    x['options']=d[[c for c in d if c.startswith('opt_')]].sum(axis=1).to_numpy()
    for c in ('make','model','fuel','gearbox','body_type','color','origin','service_history','seller_type','city'):
        x[c]=d[c].fillna('__NA__').astype(str).to_numpy()
    cols=['version','km','fuel','body_type','color','seats','doors','service_history']
    x['missing_count']=d[cols].isna().sum(axis=1).to_numpy()
    for c in ('km','version','color','service_history'): x[c.replace('service_history','service')+'_missing']=d[c].isna().to_numpy(float)
    return x


def signs(y,b):
    r=y-b
    return np.where(r < -EPS,0,np.where(r > EPS,2,1)).astype(int)


def score_auc(y,p):
    keep=y!=1; v=(y[keep]==2).astype(int)
    if len(np.unique(v))<2: return None
    a=p[keep]; return float(roc_auc_score(v,a[:,2]/np.maximum(a[:,0]+a[:,2],1e-15)))


def main(protocol,j):
    start=time.perf_counter(); path=ROOT/'data/train.csv'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==SHA
    d=pd.read_csv(path,usecols=lambda c:c!='n_messages'); y=d.discount.to_numpy(float)
    if protocol=='random':
        it,iv=list(KFold(5,shuffle=True,random_state=220319).split(d))[j-1]
        with np.load(ROOT/f'research/campagne_p53/fold_{j}.npz',allow_pickle=False) as z:
            fit,cal,idx,cp,b=z['fit'].copy(),z['cal'].copy(),z['idx'].copy(),z['cal_pred'].copy(),z['s11'].copy()
        assert np.array_equal(iv,idx)
        assert np.array_equal(np.sort(np.r_[fit,cal]),it)
        with np.load(ROOT/'research/campagne_p45/oof_aligned.npz',allow_pickle=False) as z:
            assert np.array_equal(z['id'],d.id.to_numpy(dtype=str))
            assert np.allclose(b,z['adaptive'][iv],atol=1e-12,rtol=0)
    else:
        it,iv=list(GroupKFold(5).split(d,groups=d.seller_id))[j-1]
        a,c=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=570057+j).split(it,groups=d.seller_id.iloc[it]))
        fit,cal=it[a],it[c]
        assert not set(d.seller_id.iloc[fit]) & set(d.seller_id.iloc[cal])
        assert not set(d.seller_id.iloc[it]) & set(d.seller_id.iloc[iv])
        with threadpool_limits(limits=1):
            cp=s11_predict(d.iloc[fit].copy().reset_index(drop=True),d.iloc[cal].copy().reset_index(drop=True),j)
            print('calibration S11',protocol,j,round(time.perf_counter()-start,1),flush=True)
            b=s11_predict(d.iloc[it].copy().reset_index(drop=True),d.iloc[iv].copy().reset_index(drop=True),j)
    assert not np.intersect1d(fit,cal).size and not np.intersect1d(np.r_[fit,cal],iv).size
    with threadpool_limits(limits=1):
        x=features(d.iloc[cal],d.iloc[fit],cp); v=features(d.iloc[iv],d.iloc[fit],b)
        yc=signs(y[cal],cp); yv=signs(y[iv],b)
        cats=list(x.select_dtypes(include=['object','string','category']).columns); nums=[c for c in x if c not in cats]
        prep=ColumnTransformer([('num',make_pipeline(SimpleImputer(strategy='median',add_indicator=True,
            keep_empty_features=True),StandardScaler()),nums),('cat',OneHotEncoder(handle_unknown='ignore',
            min_frequency=20,sparse_output=False),cats)],sparse_threshold=0)
        a=prep.fit_transform(x); q=prep.transform(v)
        models={'logistic':LogisticRegression(C=1,max_iter=1000,random_state=570057+j),
                'gbm':HistGradientBoostingClassifier(max_iter=120,max_depth=3,max_leaf_nodes=7,
                  min_samples_leaf=40,learning_rate=.05,l2_regularization=5,early_stopping=False,random_state=570057+j)}
        out={}; importance={}; rng=np.random.default_rng(570057+j)
        perms={k:rng.permutation(len(v)) for k in GROUPS}
        for name,model in models.items():
            model.fit(a,yc)
            def probabilities(mat):
                p=np.zeros((len(mat),3)); p[:,model.classes_.astype(int)]=model.predict_proba(mat); return p
            p=probabilities(q); out[name]=p; auc=score_auc(yv,p); importance[name]={}
            for group,cols in GROUPS.items():
                changed=v.copy(); cols=[c for c in cols if c in changed]
                changed.loc[:,cols]=v.iloc[perms[group]][cols].to_numpy()
                other=score_auc(yv,probabilities(prep.transform(changed)))
                importance[name][group]=None if auc is None or other is None else auc-other
    dest=OUT/f'{protocol}_{j}.npz'
    if dest.exists(): raise FileExistsError(dest)
    np.savez_compressed(dest,idx=iv,base=b,sign=yv,**out)
    (OUT/f'{protocol}_{j}.json').write_text(json.dumps({'fit_n':len(fit),'cal_n':len(cal),'test_n':len(iv),
        'importance':importance,'seconds':time.perf_counter()-start},indent=2),encoding='utf8')
    print(protocol,j,'sauvé',round(time.perf_counter()-start,1),flush=True)


if __name__=='__main__':
    protocol,j=sys.argv[1],int(sys.argv[2])
    lock=OUT/f'{protocol}_{j}.lock'
    if (OUT/f'{protocol}_{j}.npz').exists(): sys.exit(0)
    try:
        with lock.open('x') as handle: handle.write(str(os.getpid()))
    except FileExistsError:
        print('Pli déjà en cours',protocol,j,flush=True); sys.exit(0)
    try: main(protocol,j)
    finally: lock.unlink(missing_ok=True)
