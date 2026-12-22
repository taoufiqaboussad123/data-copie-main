"""Un pli P58, amplitudes choisies sur sous-plis internes."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import hashlib
import json
import sys
import time
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import OptimizeWarning
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import QuantileRegressor
from sklearn.model_selection import KFold, GroupKFold, GroupShuffleSplit
from threadpoolctl import threadpool_limits
from research.campagne_p57.worker import features, signs, ROOT, SHA, s11_predict

OUT=Path(__file__).resolve().parent/'validated'
OUT.mkdir(exist_ok=True)
DIRECTION=[0,.5,1,2,4]
MEDIAN=[0,.25,.5]
COLS=['s11','price_gap','year','km_missing','power','n_photos','seller_type','lat','lon','missing_count']


def prep_fit(x):
    cats=list(x.select_dtypes(include=['object','string','category']).columns); nums=[c for c in x if c not in cats]
    prep=ColumnTransformer([('num',make_pipeline(SimpleImputer(strategy='median',add_indicator=True,
          keep_empty_features=True),StandardScaler()),nums),('cat',OneHotEncoder(handle_unknown='ignore',
          min_frequency=20,sparse_output=False),cats)],sparse_threshold=0)
    return prep,prep.fit_transform(x)


def gbm(a,y,seed):
    return HistGradientBoostingClassifier(max_iter=120,max_depth=3,max_leaf_nodes=7,min_samples_leaf=40,
               learning_rate=.05,l2_regularization=5,early_stopping=False,random_state=seed).fit(a,y)


def probs(model,a):
    p=np.zeros((len(a),3)); p[:,model.classes_.astype(int)]=model.predict_proba(a); return p


def quantile_fit(x,r):
    prep=make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),StandardScaler())
    # Les catégories sont codées par une indicatrice fixe, sans apprentissage.
    def numeric(v):
        z=v[COLS].copy(); z['seller_type']=z.seller_type.eq('dealer').astype(float); return z.to_numpy(float)
    a=prep.fit_transform(numeric(x))
    model=QuantileRegressor(quantile=.5,alpha=.05,solver='highs',solver_options={'threads':1}).fit(a,r)
    return lambda v:model.predict(prep.transform(numeric(v)))


def main(protocol,j):
    start=time.perf_counter(); path=ROOT/'data/train.csv'; assert hashlib.sha256(path.read_bytes()).hexdigest()==SHA
    d=pd.read_csv(path,usecols=lambda c:c!='n_messages'); y=d.discount.to_numpy(float)
    if protocol=='random':
        it,iv=list(KFold(5,shuffle=True,random_state=220319).split(d))[j-1]
        with np.load(ROOT/f'research/campagne_p53/fold_{j}.npz',allow_pickle=False) as z:
            fit,cal,idx,cp=z['fit'].copy(),z['cal'].copy(),z['idx'].copy(),z['cal_pred'].copy()
        assert np.array_equal(idx,iv) and np.array_equal(np.sort(np.r_[fit,cal]),it)
    else:
        it,iv=list(GroupKFold(5).split(d,groups=d.seller_id))[j-1]
        a,c=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=570057+j).split(it,groups=d.seller_id.iloc[it]))
        fit,cal=it[a],it[c]
        assert not set(d.seller_id.iloc[fit]) & set(d.seller_id.iloc[cal])
        assert not set(d.seller_id.iloc[it]) & set(d.seller_id.iloc[iv])
        with threadpool_limits(limits=1):
            cp=s11_predict(d.iloc[fit].copy().reset_index(drop=True),d.iloc[cal].copy().reset_index(drop=True),j)
        print('calibration',protocol,j,round(time.perf_counter()-start,1),flush=True)
    assert not np.intersect1d(np.r_[fit,cal],iv).size and not np.intersect1d(fit,cal).size
    with np.load(ROOT/f'research/campagne_p57/{protocol}_{j}.npz',allow_pickle=False) as z:
        assert np.array_equal(z['idx'],iv)
        base=z['base'].copy(); archived=z['gbm'].copy()
    x=features(d.iloc[cal],d.iloc[fit],cp); v=features(d.iloc[iv],d.iloc[fit],base)
    yc=signs(y[cal],cp); residual=y[cal]-cp
    dir_oof=np.empty(len(cal)); med_oof=np.empty(len(cal))
    inner=list(KFold(3,shuffle=True,random_state=580058+j).split(cal) if protocol=='random' else
               GroupKFold(3).split(cal,groups=d.seller_id.iloc[cal]))
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.filterwarnings('ignore',category=OptimizeWarning,message='Unrecognized options.*')
        for a,c in inner:
            if protocol=='group': assert not set(d.seller_id.iloc[cal[a]]) & set(d.seller_id.iloc[cal[c]])
            prep,mat=prep_fit(x.iloc[a]); model=gbm(mat,yc[a],570057+j)
            p=probs(model,prep.transform(x.iloc[c])); dir_oof[c]=p[:,2]-p[:,0]
            med_oof[c]=quantile_fit(x.iloc[a],residual[a])(x.iloc[c])
        # Même règle de bornage et même masque de prix que sur le pli externe.
        flexible=d.price_firm.iloc[cal].eq(0).to_numpy()
        def loss(a,correction):
            adjusted=np.where(flexible,np.clip(cp+a*correction,0,100),cp)
            return float(abs(y[cal]-adjusted).mean())
        ds=[loss(a,dir_oof) for a in DIRECTION]
        ms=[loss(a,med_oof) for a in MEDIAN]
        ad=DIRECTION[int(np.argmin(ds))]; am=MEDIAN[int(np.argmin(ms))]
        prep,mat=prep_fit(x); full=gbm(mat,yc,570057+j)
        p=probs(full,prep.transform(v)); parity=float(abs(p-archived).max())
        assert parity<1e-8, f'P57 parity {parity}'
        med=quantile_fit(x,residual)(v)
    flex=d.price_firm.iloc[iv].eq(0).to_numpy()
    direction=np.where(flex,np.clip(base+ad*(archived[:,2]-archived[:,0]),0,100),base)
    median=np.where(flex,np.clip(base+am*med,0,100),base)
    dest=OUT/f'{protocol}_{j}.npz'
    if dest.exists(): raise FileExistsError(dest)
    np.savez_compressed(dest,idx=iv,base=base,direction=direction,median=median)
    (OUT/f'{protocol}_{j}.json').write_text(json.dumps({'direction_scale':ad,'median_scale':am,
        'direction_inner_mae':ds,'median_inner_mae':ms,'p57_parity':parity,'cal_n':len(cal),
        'seconds':time.perf_counter()-start},indent=2),encoding='utf8')
    print('pli',protocol,j,'sauvé',round(time.perf_counter()-start,1),flush=True)


if __name__=='__main__': main(sys.argv[1],int(sys.argv[2]))
