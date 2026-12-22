from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import QuantileRegressor

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
SEED=84471613
ALPHAS=[0.001,0.01,0.1,1.0]

def expr(df):
 price=np.maximum(pd.to_numeric(df.price_mad,errors='coerce').to_numpy(float),0)
 age=np.maximum(2026-pd.to_numeric(df.reg_year,errors='coerce').to_numpy(float),0)
 km=pd.to_numeric(df.km,errors='coerce').to_numpy(float)
 miss=~np.isfinite(km); km=np.where(miss,np.nan,np.maximum(km,0))
 # Units and transforms fixed in preregistration. Centering/scaling is fit per model below.
 z=np.log1p(price/1000); a=(age-10)/10; m=np.log1p(km/10000)
 base={'log_price_kMAD':z,'age_decades_from_10y':a,'log_km_10k':m,'km_missing':miss.astype(float)}
 X=dict(base)
 for n,v in base.items():
  if n!='km_missing': X[f'{n}^2']=v*v
 X['log_price*age']=z*a; X['log_price*log_km']=z*m; X['age*log_km']=a*m
 # Ratios use fixed offsets, with economic interpretations and bounded inputs.
 X['price_per_age_plus1']=np.clip(z/(1+age),-4,4)
 X['km_per_age_plus1']=np.clip(m/(1+age),-4,4)
 return pd.DataFrame(X,index=df.index).replace([np.inf,-np.inf],np.nan)

def model(alpha):
 return make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),QuantileRegressor(quantile=.5,alpha=alpha,solver='highs',fit_intercept=True))

def mae(y,p): return float(np.mean(np.abs(np.asarray(y)-np.asarray(p))))

def bootstrap_seller_gain(frame,B=3000,seed=89001):
 rng=np.random.default_rng(seed)
 ids=frame.seller_id.fillna('__NA__').astype(str).to_numpy()
 err_base=np.abs(frame.y.to_numpy()-frame.t4.to_numpy()); err_cand=np.abs(frame.y.to_numpy()-frame.pred.to_numpy())
 unique,inv=np.unique(ids,return_inverse=True); sums=np.bincount(inv,weights=err_base-err_cand); ns=np.bincount(inv)
 # Equal-probability cluster bootstrap, retaining each sampled seller's ads.
 draws=rng.integers(0,len(unique),size=(B,len(unique)))
 boot=sums[draws].sum(axis=1)/ns[draws].sum(axis=1)
 return [float(x) for x in np.quantile(boot,[.025,.975])]

train=pd.read_csv(ROOT/'data/train.csv')
y=train.discount.to_numpy(float)
X=expr(train)
folds=[]
for f in range(1,6):
 z=np.load(ROOT/f'research/campagne_p83_quater_reprise/fold_{SEED}_{f}.npz',allow_pickle=False)
 folds.append((z['train_idx'],z['idx'],z['T4']))
oof=np.full(len(train),np.nan)
rows=[]; formulas=[]
for fold,(tr,va,t4) in enumerate(folds,1):
 # The baseline is exactly zero for fixed-price ads, as in the archived T4.
 neg_tr=tr[train.price_firm.iloc[tr].to_numpy()==0]
 inner=GroupKFold(n_splits=3)
 best=(float('inf'),ALPHAS[0])
 for alpha in ALPHAS:
  losses=[]
  for aidx,bidx in inner.split(X.iloc[neg_tr],y[neg_tr],groups=train.seller_id.iloc[neg_tr].fillna('__NA__')):
   fit_idx=neg_tr[aidx]; val_idx=neg_tr[bidx]
   m=model(alpha).fit(X.iloc[fit_idx],y[fit_idx])
   losses.append(mae(y[val_idx],m.predict(X.iloc[val_idx])))
  score=float(np.mean(losses))
  if score<best[0]: best=(score,alpha)
 m=model(best[1]).fit(X.iloc[neg_tr],y[neg_tr])
 p=np.zeros(len(va),float)
 negotiable=(train.price_firm.iloc[va].to_numpy()==0)
 p[negotiable]=m.predict(X.iloc[va[negotiable]])
 p=np.clip(p,0,100); oof[va]=p
 fold_mae=mae(y[va],p)
 rows.append({'fold':fold,'n':len(va),'alpha':best[1],'inner_mae':best[0],'symbolic_mae':fold_mae,'T4_mae':mae(y[va],t4),'gain_T4_minus_symbolic':mae(y[va],t4)-fold_mae})
 co=m.named_steps['quantileregressor'].coef_
 terms=sorted(zip(X.columns,co),key=lambda q:abs(q[1]),reverse=True)
 formulas.append({'fold':fold,'alpha':best[1],'intercept_standardized':float(m.named_steps['quantileregressor'].intercept_),'nonzero_terms':[{'term':n,'coef_standardized':float(c)} for n,c in terms if abs(c)>1e-8]})
 print('fold',fold,'symbolic',round(fold_mae,5),'T4',round(rows[-1]['T4_mae'],5),'gain',round(rows[-1]['gain_T4_minus_symbolic'],5),flush=True)
# Paired metrics over the same rows and a seller-cluster bootstrap for gain.
all_t4=np.full(len(train),np.nan)
for _,va,p in folds: all_t4[va]=p
df=pd.DataFrame({'id':train.id,'seller_id':train.seller_id,'y':y,'t4':all_t4,'pred':oof})
df.to_csv(OUT/'symbolic_median_oof.csv',index=False,encoding='utf-8-sig')
assert np.isfinite(oof).all() and np.isfinite(all_t4).all()
res={'seed':SEED,'folds':rows,'overall':{'symbolic_mae':mae(y,oof),'T4_mae':mae(y,all_t4),'gain_T4_minus_symbolic':mae(y,all_t4)-mae(y,oof),'seller_bootstrap_95_gain_ci':bootstrap_seller_gain(df)},'formulas':formulas,'feature_library':list(X.columns),'protocol':'Single preregistered symbolic quantile family; same P83 outer folds; alpha selected only on 3-fold seller-grouped inner CV; price-firm rows fixed at zero; no target features, id, or n_messages.'}
(OUT/'symbolic_pilot_results.json').write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf-8')
pd.DataFrame(rows).to_csv(OUT/'symbolic_fold_results.csv',index=False,encoding='utf-8-sig')
print(json.dumps(res['overall'],ensure_ascii=False))
