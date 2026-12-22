"""Descriptive screen of a known-feature P83 gate; no gate was trained."""
from pathlib import Path
import json
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[2]; O=Path(__file__).resolve().parent
train=pd.read_csv(R/'data/train.csv'); y=train.discount.to_numpy(float); groups=train.seller_id.fillna('__MISSING__').astype(str).to_numpy()
mask=train.km.isna().to_numpy(); old_missing=(train.reg_year.le(2011)&train.price_firm.ne(1)&train.km.isna()).to_numpy()
report={}
for seed in (84471613,84471614):
 d=pd.read_csv(O/f'oof_matrix_p83_{seed}.csv')
 s11=d.pred__S11.to_numpy(float); t4=d.pred__T4.to_numpy(float); gate=np.where(mask,s11,t4)
 gain=np.abs(y-t4)-np.abs(y-gate)
 unique,inv=np.unique(groups,return_inverse=True); gsum=np.bincount(inv,weights=gain); gcount=np.bincount(inv)
 rng=np.random.default_rng(20261218+seed); B=5000
 boot=np.empty(B)
 for b in range(B):
  take=rng.integers(0,len(unique),size=len(unique)); boot[b]=gsum[take].sum()/gcount[take].sum()
 folds=d.fold.to_numpy(int)
 report[str(seed)]={
  'reference_T4_mae':float(np.abs(y-t4).mean()),'km_missing_gate_mae':float(np.abs(y-gate).mean()),'gain':float(gain.mean()),
  'gain_ci95_seller_cluster_bootstrap':[float(x) for x in np.quantile(boot,[.025,.975])],
  'fold_gains':[float(gain[folds==f].mean()) for f in sorted(np.unique(folds))],
  'km_missing_n':int(mask.sum()),'gain_on_km_missing':float(gain[mask].mean()),
  'gain_on_km_present':float(gain[~mask].mean()),
  'old_negotiable_km_missing_gain':float(gain[old_missing].mean()),
  'old_negotiable_km_missing_n':int(old_missing.sum()),
  'gate_uses_only_test_available_km_missing_flag':True,
  'selection_status':'exploratory; rule was motivated by observed P83 segment results, so intervals are conditional and not confirmatory'
 }
(O/'gate_screen.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps(report,indent=2,ensure_ascii=False))
