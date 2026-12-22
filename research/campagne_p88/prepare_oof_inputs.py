"""Validate and assemble complete OOF matrices for the P88 oracle."""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
train=pd.read_csv(ROOT/'data/train.csv')
ids=train.id.astype(str).to_numpy(); y=train.discount.to_numpy(float); n=len(y)

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def masks(d):
 return {
  'all':np.ones(len(d),bool), 'firm':d.price_firm.eq(1).to_numpy(),
  'negotiable':d.price_firm.ne(1).to_numpy(), 'km_missing':d.km.isna().to_numpy(),
  'km_present':d.km.notna().to_numpy(), 'old_le_2011':d.reg_year.le(2011).to_numpy(),
  'recent_gt_2011':d.reg_year.gt(2011).to_numpy(),
  'dealer':d.seller_type.eq('dealer').to_numpy(), 'private':d.seller_type.eq('private').to_numpy(),
  'old_negotiable_km_missing':(d.reg_year.le(2011)&d.price_firm.ne(1)&d.km.isna()).to_numpy(),
 }

def addcols(d, prefix, cols, source, order=None):
 for k,a in cols.items():
  if a.shape != (n,) or not np.isfinite(a).all(): raise ValueError(f'{source}:{k} invalid shape/values')
  d[f'pred__{prefix}{k}']=a if order is None else a[order]

# Verify source fingerprint and P83-quater file digests without rewriting historical archives.
integ=json.loads((ROOT/'research/campagne_p83_quater_reprise/integrite.json').read_text(encoding='utf-8'))
train_hash=sha(ROOT/'data/train.csv')
assert train_hash==integ['original_hashes']['data/train.csv'], 'train.csv fingerprint mismatch'
checks=json.loads((ROOT/'research/campagne_p83_quater_reprise/verifications.json').read_text(encoding='utf-8'))
for rel,expected in checks['sha256'].items():
 p=ROOT/'research/campagne_p83_quater_reprise'/rel
 assert sha(p)==expected, f'hash mismatch: {p}'
assert checks['status']=='passed' and checks['folds']==10 and checks['originals_unchanged']

# P83-quater: separate matrices per seed; every row is externally held out exactly once.
summary={'train_sha256':train_hash,'target':{'n':n,'missing':int(np.isnan(y).sum()),'unique':int(pd.Series(y).nunique()),'min':float(y.min()),'max':float(y.max()),'counts':{str(k):int(v) for k,v in pd.Series(y).value_counts().sort_index().items()}},'sources':{},'p83_seeds':{}}
for seed in (84471613,84471614):
 fold_pred={k:np.full(n,np.nan) for k in ('S11','T3','T4')}; seen=np.zeros(n,int); fold_id=np.full(n,-1,int)
 for f in range(1,6):
  path=ROOT/f'research/campagne_p83_quater_reprise/fold_{seed}_{f}.npz'
  with np.load(path,allow_pickle=False) as z:
   ix=z['idx']; tr=z['train_idx']
   assert len(np.unique(ix))==len(ix) and len(np.unique(tr))==len(tr)
   assert not np.intersect1d(ix,tr).size
   assert np.array_equal(np.sort(np.r_[ix,tr]),np.arange(n)), f'fold partition invalid: {seed}/{f}'
   assert np.array_equal(z['id'],ids[ix]), f'ID order mismatch {seed}/{f}'
   assert np.isnan(fold_pred['S11'][ix]).all(), f'duplicate validation assignment {seed}/{f}'
   for k in fold_pred: fold_pred[k][ix]=z[k]
   assert np.max(np.abs(z['T4']-.5*z['S11']-.5*z['T3']))<1e-10
   assert np.array_equal(z['S11'][train.iloc[ix].price_firm.eq(1).to_numpy()],z['T3'][train.iloc[ix].price_firm.eq(1).to_numpy()])
   seen[ix]+=1; fold_id[ix]=f
 assert np.all(seen==1) and all(np.isfinite(a).all() for a in fold_pred.values())
 d=train.copy(); d['fold']=fold_id
 for name,mask in masks(d).items(): d['segment__'+name]=mask.astype(int)
 for k,a in fold_pred.items(): d['pred__'+k]=a
 out=OUT/f'oof_matrix_p83_{seed}.csv'; d[['id','discount','fold']+[f'segment__{x}' for x in masks(d)]+[f'pred__{x}' for x in fold_pred]].rename(columns={'id':'row_id','discount':'target'}).to_csv(out,index=False)
 summary['p83_seeds'][str(seed)]={'coverage_exactly_once':True,'fold_sizes':{str(f):int((fold_id==f).sum()) for f in range(1,6)},'mae':{k:float(np.abs(y-v).mean()) for k,v in fold_pred.items()},'fold_gains_T4_vs_S11':[float(np.mean(np.abs(y[fold_id==f]-fold_pred['S11'][fold_id==f])-np.abs(y[fold_id==f]-fold_pred['T4'][fold_id==f]))) for f in range(1,6)],'input_csv':out.name}
 summary['sources'][out.name]=sha(out)

# Legacy OOF family on common 220319 rows: inspect and align by original index/ID.
legacy=pd.DataFrame({'row_id':ids,'target':y})
# P31 arrays have explicit indices and fold IDs.
with np.load(ROOT/'research/campagne_p31/oof_aligned.npz',allow_pickle=False) as z31:
 ix=z31['idx']; assert np.array_equal(np.sort(ix),np.arange(n)) and len(np.unique(ix))==n
 assert np.array_equal(z31['id'][np.argsort(ix)],ids)
 fold31=np.empty(n,int); fold31[ix]=z31['fold']
 for k in ('s9','p26_adaptive','p25bis_selected','p29_mass','p29_truncated','s9_75_mass_25','s9_50_mass_50','s9_75_trunc_25','s9_50_mass_25_trunc_25','s9_75_p26_25','historic_mass','historic_trunc'):
  a=np.empty(n,float); a[ix]=z31[k]; legacy['pred__P31_'+k]=a
# P36 arrays explicitly include target/index/fold.
with np.load(ROOT/'research/campagne_p36/oof_aligned.npz',allow_pickle=False) as z36:
 ix=z36['idx']; assert np.array_equal(np.sort(ix),np.arange(n)) and np.array_equal(z36['id'][np.argsort(ix)],ids)
 assert np.allclose(z36['y'][np.argsort(ix)],y,rtol=0,atol=0)
 assert np.array_equal(z36['fold'][np.argsort(ix)],fold31[np.argsort(ix)])
 for k in ('base','noM','full','blend_base','blend_noM','blend_full'):
  a=np.empty(n,float); a[ix]=z36[k]; legacy['pred__P36_'+k]=a
# P45 arrays are stored in train ID order, no explicit fold/index; report documents 220319.
with np.load(ROOT/'research/campagne_p45/oof_aligned.npz',allow_pickle=False) as z45:
 ix=pd.Index(ids).get_indexer(z45['id'].astype(str)); assert np.all(ix>=0) and len(np.unique(ix))==n
 for k in ('p44','km','weighted','adaptive'):
  a=np.full(n,np.nan); a[ix]=z45[k]; legacy['pred__P45_'+k]=a
# P83-ter shares the historical 220319 partition; ensure each fold exactly matches.
seen=np.zeros(n,int); fold83=np.full(n,-1,int)
for f in range(1,6):
 with np.load(ROOT/f'research/campagne_p83_ter/fold_{f}.npz',allow_pickle=False) as z:
  ix=z['idx']; tr=z['train_idx']; assert np.array_equal(np.sort(np.r_[ix,tr]),np.arange(n)); assert not np.intersect1d(ix,tr).size
  assert np.array_equal(z['id'],ids[ix]); assert np.array_equal(np.sort(ix),np.flatnonzero(fold31==f) if set(np.unique(fold31))==set(range(5)) else np.sort(ix))
  # P83-ter labels each validation row by file; associate 0-based campaign fold.
  seen[ix]+=1; fold83[ix]=f
  for k in ('T0','T1','T2','T3','T4','S11_T2'):
   if f==1: legacy[f'pred__P83ter_{k}']=np.full(n,np.nan)
   legacy.loc[ix,f'pred__P83ter_{k}']=z[k]
assert np.all(seen==1) and np.array_equal(fold83,fold31), 'P83-ter and legacy fold assignments differ'
legacy['fold']=fold31
for name,mask in masks(train).items(): legacy['segment__'+name]=mask.astype(int)
preds=[c for c in legacy if c.startswith('pred__')]
assert all(legacy[c].notna().all() and np.isfinite(legacy[c].to_numpy(float)).all() for c in preds)
legacy_path=OUT/'oof_matrix_legacy_220319.csv'
legacy.to_csv(legacy_path,index=False)
summary['legacy_220319']={'prediction_columns':preds,'coverage_exactly_once_all_sources':True,'n_models':len(preds),'fold_sizes':{str(k):int(v) for k,v in pd.Series(fold31).value_counts().sort_index().items()},'mae':{c.removeprefix('pred__'):float(np.abs(y-legacy[c].to_numpy(float)).mean()) for c in preds},'input_csv':legacy_path.name}
summary['sources'][legacy_path.name]=sha(legacy_path)
# P86-bis is one external pilot fold only; retain it as a note, not in full-coverage oracle.
with np.load(ROOT/'research/campagne_p86_bis/pilot.npz',allow_pickle=False) as z:
 ix=z['idx']; assert len(ix)==1000 and len(np.unique(ix))==1000 and np.array_equal(z['id'],ids[ix])
 summary['partial_pilots']={'P86-bis_fold1':{'n':len(ix),'not_in_full_coverage_oracle':True,'available_predictions':[k for k in z.files if k.startswith(('T','blend','noage'))]}}
(OUT/'input_integrity.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps({'target':summary['target'],'p83':summary['p83_seeds'],'legacy_models':len(preds),'legacy_mae':summary['legacy_220319']['mae'],'partial':summary['partial_pilots']},indent=2,ensure_ascii=False))

