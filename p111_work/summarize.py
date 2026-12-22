from pathlib import Path
import json, numpy as np, pandas as pd
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'p111_work';O=ROOT/'deliverables/P111'
a=pd.read_csv(O/'P110_FULL_OOF.csv').sort_values('idx').reset_index(drop=True)
b=pd.concat([pd.read_csv(D/f'group_{f}.csv') for f in range(1,6)]).sort_values('idx').reset_index(drop=True)
assert a.idx.is_unique and len(a)==len(b)==5000
for c in ('idx','id','fold','y','fresh_context','fresh_context_P106_pool','P106'):
    assert np.array_equal(a[c],b[c]) if c in ('idx','id','fold') else np.allclose(a[c],b[c],rtol=0,atol=1e-12)
b['seller_id']=a.seller_id
b.to_csv(O/'P111_FULL_OOF.csv',index=False)
sellers,gi=np.unique(b.seller_id,return_inverse=True)
sizes=np.bincount(gi); rng=np.random.default_rng(1112026); boot=rng.integers(0,len(sellers),size=(5000,len(sellers)),dtype=np.int32)
den=sizes[boot].sum(axis=1)
rows=[];folds=[]
for m in ['focus','focus_pool','risk','risk_pool','risk_interact','risk_interact_pool']:
    ctrl='fresh_context_P106_pool' if m.endswith('_pool') else 'fresh_context'
    e=abs(b.y-b[m]); r=abs(b.y-b[ctrl]);d=r-e
    gs=np.bincount(gi,weights=d)
    ci=np.quantile(gs[boot].sum(axis=1)/den,[.025,.975])
    wins=0
    for f in range(1,6):
        mask=b.fold==f; gain=float(d[mask].mean());wins+=gain>0
        folds.append(dict(model=m,control=ctrl,fold=f,n=int(mask.sum()),mae=float(e[mask].mean()),control_mae=float(r[mask].mean()),gain=gain))
    rows.append(dict(model=m,control=ctrl,n=len(b),mae=float(e.mean()),control_mae=float(r.mean()),gain=float(d.mean()),ci_lo=float(ci[0]),ci_hi=float(ci[1]),folds_won=wins,promoted=bool(m.endswith('_pool') and d.mean()>=.03 and wins>=4 and ci[0]>0)))
pd.DataFrame(rows).to_csv(O/'P111_RESULTS.csv',index=False)
pd.DataFrame(folds).to_csv(O/'P111_FOLDS.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False))
print("All optimizer results: ")
for f in range(1,6):
    j=json.load(open(D/f'fit_{f}.json'));print(f,{k:j[k]['success'] for k in ['focus','risk','risk_interact']},j['P110_replay_max_abs'])
