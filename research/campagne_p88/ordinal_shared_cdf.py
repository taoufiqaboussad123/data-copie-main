"""Shared-threshold proportional-odds baseline evaluated on fixed outer folds."""
from pathlib import Path
import json,time,warnings
import numpy as np,pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning

ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent
CFG=json.loads((OUT/'ordinal_pilot_config.json').read_text(encoding='utf-8-sig'))
SEED=CFG['validation_seed']; TH=np.array(CFG['thresholds'],float)
D=pd.read_csv(ROOT/'data/train.csv'); y=D.discount.to_numpy(float); ids=D.id.astype(str).to_numpy()
BASE=pd.read_csv(OUT/f'oof_matrix_p83_{SEED}.csv')
assert np.array_equal(BASE.row_id.astype(str).to_numpy(),ids)
assert np.array_equal(BASE.target.to_numpy(float),y)
fold=BASE.fold.to_numpy(int); pred=np.full(len(y),np.nan); cdf_all=np.full((len(y),len(TH)),np.nan)
feature_cols=[c for c in D.columns if c not in CFG['feature_exclusions']]
raw=D[feature_cols].copy()
cat_cols=[c for c in feature_cols if not pd.api.types.is_numeric_dtype(raw[c].dtype)]
num_cols=[c for c in feature_cols if c not in cat_cols]
for c in cat_cols: raw[c]=raw[c].fillna('__MISSING__').astype(str)
fold_results=[]; n_iters=[]; start=time.perf_counter()
for f in range(1,6):
    path=ROOT/f'research/campagne_p83_quater_reprise/fold_{SEED}_{f}.npz'
    with np.load(path,allow_pickle=False) as z:
        ix=z['idx']; tr=z['train_idx']; assert np.array_equal(np.sort(np.r_[ix,tr]),np.arange(len(y)))
        assert np.array_equal(z['id'],ids[ix]); baseline=z['T4'].copy()
    ytr=y[tr]; blocks=[]; labels=[]; active=[]
    for t in TH:
        lab=(ytr<=t).astype(np.int8)
        if lab.min()==lab.max(): continue
        xb=raw.iloc[tr].copy(); xb['__threshold__']=f'{t:.3f}'
        blocks.append(xb); labels.append(lab); active.append(float(t))
    xlong=pd.concat(blocks,ignore_index=True); ylong=np.concatenate(labels)
    cat_long=cat_cols+['__threshold__']; min_freq=int(CFG['one_hot_encoder']['min_frequency']*len(active))
    prep=ColumnTransformer([
      ('num',Pipeline([('imputer',SimpleImputer(strategy='median',add_indicator=True)),('scale',StandardScaler())]),num_cols),
      ('cat',Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore',min_frequency=min_freq))]),cat_long),
    ],sparse_threshold=1.0)
    lr=CFG['logistic_regression'].copy(); lr['random_state']=int(CFG['model_seed_base']+f)
    model=Pipeline([('prep',prep),('ordinal_logit',LogisticRegression(**lr))])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',ConvergenceWarning)
        model.fit(xlong,ylong)
    n_iters.append(int(model.named_steps['ordinal_logit'].n_iter_[0]))
    probs=np.zeros((len(ix),len(TH)),float); active_set=set(active)
    for j,t in enumerate(TH):
        if float(t) not in active_set:
            probs[:,j]=float(np.all(ytr<=t)); continue
        xv=raw.iloc[ix].copy(); xv['__threshold__']=f'{t:.3f}'
        probs[:,j]=model.predict_proba(xv)[:,1]
    probs=np.maximum.accumulate(np.clip(probs,0,1),axis=1); cdf_all[ix]=probs
    med=np.full(len(ix),float(TH[-1]))
    for i,row in enumerate(probs):
        if row[0]>=.5: med[i]=0.; continue
        if row[1]>=.5: med[i]=.3; continue
        above=np.flatnonzero(row>=.5)
        if not len(above): continue
        j=int(above[0]); lo,hi=float(TH[j-1]),float(TH[j]); flo,fhi=float(row[j-1]),float(row[j])
        med[i]=lo if fhi<=flo else lo+(.5-flo)/(fhi-flo)*(hi-lo)
    pred[ix]=med
    fold_results.append({'fold':f,'n':int(len(ix)),'active_threshold_count':len(active),'n_iter':n_iters[-1],'convergence_warning':any(issubclass(w.category,ConvergenceWarning) for w in caught),'mae':float(np.abs(y[ix]-med).mean()),'t4_mae':float(np.abs(y[ix]-baseline).mean()),'gain_vs_t4':float((np.abs(y[ix]-baseline)-np.abs(y[ix]-med)).mean()),'brier_mean':float(np.mean((probs-(y[ix,None]<=TH[None,:]))**2)),'crps_grid_mean':float(np.mean(np.trapezoid((probs-(y[ix,None]<=TH[None,:]))**2,x=TH,axis=1))),'max_monotonicity_violation':float(max(0.,-np.diff(probs,axis=1).min()))})
    print(f'fold={f} MAE={fold_results[-1]["mae"]:.5f} T4={fold_results[-1]["t4_mae"]:.5f} gain={fold_results[-1]["gain_vs_t4"]:+.5f} iterations={n_iters[-1]}',flush=True)
assert np.isfinite(pred).all() and np.isfinite(cdf_all).all()
gain=np.abs(y-BASE.pred__T4.to_numpy(float))-np.abs(y-pred)
groups=D.seller_id.fillna('__MISSING__').astype(str).to_numpy(); _,inv=np.unique(groups,return_inverse=True)
gsum=np.bincount(inv,weights=gain); gcount=np.bincount(inv); rng=np.random.default_rng(885000); B=5000; boot=np.empty(B)
for b in range(B):
    take=rng.integers(0,len(gsum),size=len(gsum)); boot[b]=gsum[take].sum()/gcount[take].sum()
summary={'status':'complete','seed':SEED,'model_seed_base':CFG['model_seed_base'],'n':len(y),'feature_columns':feature_cols,'categorical_columns':cat_cols,'excluded_columns':CFG['feature_exclusions'],'thresholds':TH.tolist(),'parameters':CFG['logistic_regression'],'one_hot_encoder':CFG['one_hot_encoder'],'fold_results':fold_results,'mae':float(np.abs(y-pred).mean()),'t4_mae':float(np.abs(y-BASE.pred__T4.to_numpy(float)).mean()),'gain_vs_t4':float(gain.mean()),'gain_ci95_seller_cluster_bootstrap':[float(x) for x in np.quantile(boot,[.025,.975])],'all_folds_gain_positive':bool(all(r['gain_vs_t4']>0 for r in fold_results)),'brier_mean':float(np.mean((cdf_all-(y[:,None]<=TH[None,:]))**2)),'crps_grid_mean':float(np.mean(np.trapezoid((cdf_all-(y[:,None]<=TH[None,:]))**2,x=TH,axis=1))),'max_monotonicity_violation':float(max(0.,-np.diff(cdf_all,axis=1).min())),'max_iterations_reached':bool(any(i>=CFG['logistic_regression']['max_iter'] for i in n_iters)),'seconds':time.perf_counter()-start,'selection':'no tuning; pre-registered 0.02 MAE stop/go rule'}
np.savez_compressed(OUT/'ordinal_shared_cdf_oof.npz',idx=np.arange(len(y)),id=ids,fold=fold,y=y,pred=pred,cdf=cdf_all,thresholds=TH)
(OUT/'ordinal_pilot_results.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps({k:summary[k] for k in ('mae','t4_mae','gain_vs_t4','gain_ci95_seller_cluster_bootstrap','all_folds_gain_positive','brier_mean','crps_grid_mean','max_monotonicity_violation','max_iterations_reached','seconds')},indent=2,ensure_ascii=False))

