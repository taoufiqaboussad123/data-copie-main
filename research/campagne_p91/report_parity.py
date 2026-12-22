"""Document the parity gate without generating putative exact predictions."""
from pathlib import Path
import hashlib
import json
import sys
import platform
import numpy as np
import pandas as pd
import scipy
import sklearn
import lightgbm
import catboost

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
source = ROOT / 'research/campagne_p83_quater_reprise'
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
checked = json.loads((source/'verifications.json').read_text(encoding='utf-8'))['sha256']
integrity = json.loads((source/'integrite.json').read_text(encoding='utf-8'))['original_hashes']
checks = []
for k, h in checked.items():
    if k.startswith('fold_'):
        f = source/k
        checks.append(dict(path=str(f.relative_to(ROOT)), expected=h, actual=sha(f), passed=sha(f)==h))
for k,h in integrity.items():
    f=ROOT/k
    checks.append(dict(path=k, expected=h, actual=sha(f) if f.exists() else None,
                       passed=sha(f)==h if f.exists() else None))
for manifest, rel in [('research/campagne_p22/run_info.json','research/campagne_p22/run.py'),
                      ('research/campagne_p28/manifest.json','research/campagne_p28/run_executed.py')]:
    m=json.loads((ROOT/manifest).read_text(encoding='utf-8'))
    h=m['script_sha256'] if 'script_sha256' in m else m['sha256'][rel]
    actual=sha(ROOT/rel)
    checks.append(dict(path=rel,expected=h,actual=actual,passed=actual==h))
pd.DataFrame(checks).to_csv(OUT/'source_integrity.csv',index=False)

d=pd.read_csv(ROOT/'data/train.csv',usecols=lambda c:c!='n_messages')
y=d.discount.to_numpy(float)
base=[]
for seed in (84471613,84471614):
    for fold in range(1,6):
        with np.load(source/f'fold_{seed}_{fold}.npz',allow_pickle=False) as z:
            ii,iv=z['train_idx'],z['idx']; assert len(ii)==4000 and len(iv)==1000
            assert not np.intersect1d(ii,iv).size and np.array_equal(d.id.iloc[iv].to_numpy(str),z['id'])
            assert np.allclose(z['T4'],.5*z['S11']+.5*z['T3'],atol=1e-10,rtol=0)
            base.append(dict(seed=seed,fold=fold,n=len(iv),mae_T4=float(np.abs(y[iv]-z['T4']).mean()),
                             exact_GP_MAE=np.nan,gain=np.nan,status='blocked_parity' if (seed,fold)==(84471613,1) else 'not_run'))
pd.DataFrame(base).to_csv(OUT/'EXPERIMENT_RESULTS.csv',index=False)

with np.load(source/'fold_84471613_1.npz',allow_pickle=False) as z, np.load(OUT/'exact_run/cdf_84471613_1.npz',allow_pickle=False) as c:
    iv=z['idx']; assert np.array_equal(c['idx'],iv)
    q=d.iloc[iv].copy(); q['T3_archived']=z['T3'];q['T3_reconstructed']=c['T3_reconstructed']
    q['abs_parity_error']=np.abs(q.T3_archived-q.T3_reconstructed)
    q['failed_parity']=q.abs_parity_error.ge(1e-8)
    q['id']=q.id.astype(str)
    q[['id','seller_id','T3_archived','T3_reconstructed','abs_parity_error','failed_parity']].to_csv(OUT/'parity_rows.csv',index=False)
    q.groupby('seller_id',dropna=False).abs_parity_error.agg(['count','mean','max']).reset_index().to_csv(OUT/'parity_by_seller.csv',index=False)
    masks={'all':np.ones(len(q),bool),'negotiable':q.price_firm.eq(0),'firm':q.price_firm.eq(1),
           'old':q.reg_year.le(2011),'km_missing_or_zero':q.km.isna()|q.km.eq(0),
           'private':q.seller_type.eq('private'),'dealer':q.seller_type.eq('dealer'),
           'old_negotiable_no_km':q.reg_year.le(2011)&q.price_firm.eq(0)&(q.km.isna()|q.km.eq(0))}
    rows=[]
    for name,m in masks.items():
        e=q.loc[m,'abs_parity_error']; rows.append(dict(segment=name,n=len(e),mean_abs_parity_error=e.mean(),max_abs_parity_error=e.max(),failed=int(e.ge(1e-8).sum())))
    pd.DataFrame(rows).to_csv(OUT/'PARITY_SEGMENTS.csv',index=False)
    atom_count={str(a):{'archived':int((q.T3_archived==a).sum()),'reconstructed':int((q.T3_reconstructed==a).sum()),
                        'assignment_disagreements':int(((q.T3_archived==a)!=(q.T3_reconstructed==a)).sum())} for a in (0.,.3)}
    parity=dict(seed=84471613,fold=1,rows=len(q),mean_abs=float(q.abs_parity_error.mean()),
                max_abs=float(q.abs_parity_error.max()),discrepancies=int(q.failed_parity.sum()),
                tolerance=1e-8,atoms=atom_count,gate_passed=False)
runtime=dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,pandas=pd.__version__,
             scipy=scipy.__version__,sklearn=sklearn.__version__,lightgbm=lightgbm.__version__,catboost=catboost.__version__)
(OUT/'parity_diagnostics.json').write_text(json.dumps({'parity':parity,'runtime':runtime,'retry':json.loads((OUT/'retry_historical_import.json').read_text())},indent=2),encoding='utf-8')
print(json.dumps(parity,indent=2))
