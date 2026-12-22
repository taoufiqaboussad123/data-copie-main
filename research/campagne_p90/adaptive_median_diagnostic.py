from __future__ import annotations
import json,time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import RobustScaler

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
SEED=84471613
SPACE_NAMES=['original_mixed','economic','categorical']
CONFIGS=[('uniform',15,0.0),('uniform',35,0.0),('uniform',75,0.0),('gaussian',35,0.5),('gaussian',35,1.0),('gaussian',35,2.0)]
CONT=['log_price','age_decades','log_km','km_missing','engine_l','fiscal_power','n_photos','seller_ads_log','seller_age_log','title_length','desc_length','lat','lon']
ECON=[0,1,2,3]
CAT=['make','model','version','city','seller_type','fuel','gearbox','body_type','service_history','origin','first_owner','price_firm']

def raw_cont(df):
 p=pd.to_numeric(df.price_mad,errors='coerce').to_numpy(float)
 year=pd.to_numeric(df.reg_year,errors='coerce').to_numpy(float)
 km=pd.to_numeric(df.km,errors='coerce').to_numpy(float); miss=~np.isfinite(km)
 out=np.column_stack([
  np.log1p(np.maximum(p,0)/1000), (2026-year)/10,
  np.log1p(np.maximum(km,0)/10000),miss.astype(float),
  pd.to_numeric(df.engine_l,errors='coerce'),pd.to_numeric(df.fiscal_power,errors='coerce'),
  pd.to_numeric(df.n_photos,errors='coerce'),np.log1p(np.maximum(pd.to_numeric(df.seller_n_ads,errors='coerce'),0)),
  np.log1p(np.maximum(pd.to_numeric(df.seller_since_months,errors='coerce'),0)),
  pd.to_numeric(df.title_length,errors='coerce'),pd.to_numeric(df.desc_length,errors='coerce'),
  pd.to_numeric(df.lat,errors='coerce'),pd.to_numeric(df.lon,errors='coerce')])
 return out

def pair_distances(ref,query):
 a=raw_cont(ref); b=raw_cont(query)
 med=np.nanmedian(a,axis=0); med=np.where(np.isfinite(med),med,0.)
 ai=np.where(np.isfinite(a),a,med); bi=np.where(np.isfinite(b),b,med)
 scaler=RobustScaler(quantile_range=(25,75)).fit(ai)
 az=scaler.transform(ai); bz=scaler.transform(bi)
 # Columns with no spread are finite after RobustScaler; cap extreme extrapolation for stable distance.
 az=np.nan_to_num(np.clip(az,-20,20),nan=0.,posinf=20.,neginf=-20.)
 bz=np.nan_to_num(np.clip(bz,-20,20),nan=0.,posinf=20.,neginf=-20.)
 dnum=np.sqrt(np.maximum(cdist(bz,az,'sqeuclidean')/az.shape[1],0)).astype(np.float32)
 decon=np.sqrt(np.maximum(cdist(bz[:,ECON],az[:,ECON],'sqeuclidean')/len(ECON),0)).astype(np.float32)
 dcat=np.zeros((len(query),len(ref)),dtype=np.float32)
 for col in CAT:
  qa=query[col].astype('string').fillna('__MISSING__').astype(str).to_numpy()
  ra=ref[col].astype('string').fillna('__MISSING__').astype(str).to_numpy()
  dcat += (qa[:,None] != ra[None,:]).astype(np.float32)
 dcat /= len(CAT)
 return {'original_mixed':0.5*dnum+0.5*dcat,'economic':decon,'categorical':dcat}

def prepare_sorted(D, ref_seller, query_seller):
 D=D.copy()
 rs=np.asarray(ref_seller,dtype=str); qs=np.asarray(query_seller,dtype=str)
 same=qs[:,None]==rs[None,:]
 D[same]=np.inf
 order=np.argsort(D,axis=1,kind='stable')
 ds=np.take_along_axis(D,order,axis=1)
 return order,ds

def weighted_q(y, w, q):
 # y,w are (n_query,k); exact weighted empirical quantile, no smoothing.
 ix=np.argsort(y,axis=1,kind='stable')
 ys=np.take_along_axis(y,ix,axis=1); ws=np.take_along_axis(w,ix,axis=1)
 c=np.cumsum(ws,axis=1); total=c[:,-1]
 pos=(c>=q*total[:,None]).argmax(axis=1)
 row=np.arange(len(y)); return ys[row,pos]

def predict_neighbors(y_ref, order, ds, k, mode, mult):
 n=len(order); idx=order[:,:k]; dd=ds[:,:k]
 ybank=np.asarray(y_ref,float)[idx]
 if mode=='uniform': w=np.ones_like(dd,dtype=float)
 else:
  h=np.maximum(dd[:,-1]*mult,1e-8)
  w=np.exp(-0.5*(dd/h[:,None])**2)
  w=np.where(np.isfinite(dd),w,0.)
 sw=w.sum(axis=1,keepdims=True); w=np.divide(w,sw,out=np.zeros_like(w),where=sw>0)
 pred=weighted_q(ybank,w,.5)
 p0=(w*(ybank==0)).sum(axis=1); p03=(w*(ybank==.3)).sum(axis=1)
 q25=weighted_q(ybank,w,.25); q75=weighted_q(ybank,w,.75)
 eff=1.0/np.maximum((w*w).sum(axis=1),1e-12)
 return pred,p0,p03,q75-q25,eff

def mae(y,p): return float(np.mean(np.abs(np.asarray(y)-np.asarray(p))))
def brier(y,p): return float(np.mean((np.asarray(y)-np.asarray(p))**2))
def code(c): return f'{c[0]}_k{c[1]}_h{c[2]:g}'
def config_list(): return CONFIGS

start=time.perf_counter(); df=pd.read_csv(ROOT/'data/train.csv'); y=df.discount.to_numpy(float)
all_oof={s:np.full(len(df),np.nan) for s in SPACE_NAMES+['random']}
meta={s:{k:np.full(len(df),np.nan) for k in ['p0','p03','iqr','effn','k']} for s in SPACE_NAMES+['random']}
fold_logs=[]; inner_logs=[]
for f in range(1,6):
 z=np.load(ROOT/f'research/campagne_p83_quater_reprise/fold_{SEED}_{f}.npz',allow_pickle=False)
 tr=z['train_idx']; va=z['idx']; t4=z['T4']; ytr=y[tr]; yva=y[va]
 groups=df.seller_id.iloc[tr].fillna('__MISSING__').astype(str).to_numpy()
 cv=GroupKFold(n_splits=3); scores={s:{c:[] for c in CONFIGS} for s in SPACE_NAMES}
 for ia,ib in cv.split(tr,ytr,groups):
  ir=tr[ia]; iv=tr[ib]
  dists=pair_distances(df.iloc[ir],df.iloc[iv])
  for space,D in dists.items():
   order,ds=prepare_sorted(D,df.seller_id.iloc[ir],df.seller_id.iloc[iv])
   for c in CONFIGS:
    pp,*_=predict_neighbors(y[ir],order,ds,c[1],c[0],c[2])
    scores[space][c].append(mae(y[iv],pp))
 for space in SPACE_NAMES:
  best=min(CONFIGS,key=lambda c:np.mean(scores[space][c]))
  inner_logs.append({'fold':f,'space':space,'selected':code(best),'inner_mae':float(np.mean(scores[space][best])),'all_config_inner_mae':{code(c):float(np.mean(scores[space][c])) for c in CONFIGS}})
  dists=pair_distances(df.iloc[tr],df.iloc[va]); order,ds=prepare_sorted(dists[space],df.seller_id.iloc[tr],df.seller_id.iloc[va])
  # Save selected and reference k=35 uniform separately; selection uses inner CV only.
  for c,name in [(best,space),(('uniform',35,0.),space+'_knn35')]:
   if name not in all_oof: all_oof[name]=np.full(len(df),np.nan); meta[name]={k:np.full(len(df),np.nan) for k in ['p0','p03','iqr','effn','k']}
   pp,p0,p03,iqr,eff=predict_neighbors(y[tr],order,ds,c[1],c[0],c[2])
   all_oof[name][va]=pp
   for key,val in [('p0',p0),('p03',p03),('iqr',iqr),('effn',eff),('k',np.full(len(va),c[1]))]:meta[name][key][va]=val
   fold_logs.append({'fold':f,'space':name,'config':code(c),'n':len(va),'mae':mae(yva,pp),'T4_mae':mae(yva,t4),'gain_T4_minus_candidate':mae(yva,t4)-mae(yva,pp),'brier_p0':brier((yva==0).astype(float),p0),'brier_p03':brier((yva==.3).astype(float),p03),'mean_local_iqr':float(np.mean(iqr)),'mean_effective_n':float(np.mean(eff))})
 # Seeded random neighbor control, fixed k=35, excluding same seller.
 rng=np.random.default_rng(90000+f); seller_tr=df.seller_id.iloc[tr].fillna('__MISSING__').astype(str).to_numpy(); seller_va=df.seller_id.iloc[va].fillna('__MISSING__').astype(str).to_numpy()
 pred=[]; pzeros=[]; p03s=[]; iqr=[]; eff=[]
 for s in seller_va:
  elig=np.flatnonzero(seller_tr!=s)
  ix=rng.choice(elig,size=min(35,len(elig)),replace=False); yy=y[tr[ix]]
  ww=np.full(len(ix),1/len(ix)); pred.append(float(weighted_q(yy[None,:],ww[None,:],.5)[0]));pzeros.append(float(np.mean(yy==0)));p03s.append(float(np.mean(yy==.3)));iqr.append(float(np.quantile(yy,.75)-np.quantile(yy,.25)));eff.append(float(len(ix)))
 pp=np.asarray(pred); pzeros=np.asarray(pzeros);p03s=np.asarray(p03s);iqr=np.asarray(iqr);eff=np.asarray(eff)
 all_oof['random'][va]=pp
 for key,val in [('p0',pzeros),('p03',p03s),('iqr',iqr),('effn',eff),('k',np.full(len(va),35))]:meta['random'][key][va]=val
 fold_logs.append({'fold':f,'space':'random','config':'random_k35','n':len(va),'mae':mae(yva,pp),'T4_mae':mae(yva,t4),'gain_T4_minus_candidate':mae(yva,t4)-mae(yva,pp),'brier_p0':brier((yva==0).astype(float),pzeros),'brier_p03':brier((yva==.3).astype(float),p03s),'mean_local_iqr':float(np.mean(iqr)),'mean_effective_n':float(np.mean(eff))})
 print(f'fold {f} complete',flush=True)

out=df[['id','seller_id','discount']].copy().rename(columns={'discount':'y'}); out['T4']=np.nan
for f in range(1,6):
 z=np.load(ROOT/f'research/campagne_p83_quater_reprise/fold_{SEED}_{f}.npz',allow_pickle=False);out.loc[z['idx'],'T4']=z['T4']
for s,p in all_oof.items():
 if np.isfinite(p).all():
  out['pred_'+s]=p
  for m,v in meta[s].items():out[f'{m}_{s}']=v
out.to_csv(OUT/'adaptive_median_oof.csv',index=False,encoding='utf-8-sig')
fold_df=pd.DataFrame(fold_logs); fold_df.to_csv(OUT/'adaptive_median_fold_results.csv',index=False,encoding='utf-8-sig')
# report summaries on primary outer OOF; fold means, calibration, and paired residual complementarity.
summary=[]
for s,p in all_oof.items():
 if not np.isfinite(p).all():continue
 obs=out; pp=p
 if s in meta:
  p0=meta[s]['p0']; p03=meta[s]['p03']; iqr=meta[s]['iqr']; eff=meta[s]['effn']
 else: continue
 summary.append({'space':s,'MAE':mae(y,pp),'T4_MAE':mae(y,out.T4),'gain_T4_minus_candidate':mae(y,out.T4)-mae(y,pp),'residual_corr_T4':float(np.corrcoef(y-out.T4,y-pp)[0,1]),'brier_p0':brier((y==0).astype(float),p0),'brier_p03':brier((y==.3).astype(float),p03),'mean_local_iqr':float(np.mean(iqr)),'mean_effective_n':float(np.mean(eff)),'folds_won':int((fold_df[fold_df.space==s].gain_T4_minus_candidate>0).sum())})
summary_df=pd.DataFrame(summary);summary_df.to_csv(OUT/'adaptive_median_summary.csv',index=False,encoding='utf-8-sig')
(OUT/'adaptive_median_diagnostics.json').write_text(json.dumps({'primary_seed':SEED,'inner_selection':inner_logs,'fold_results':fold_logs,'summary':summary,'seconds':time.perf_counter()-start,'config_grid':[{'mode':c[0],'k':c[1],'bandwidth_multiplier':c[2]} for c in CONFIGS]},indent=2,ensure_ascii=False),encoding='utf-8')
print(summary_df.to_string(index=False))
