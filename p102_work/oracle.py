"""OOF oracle headroom diagnostic: labels are used for analysis only.
Oracle never creates a test candidate. Report hull and best individual expert
per observation so user sees whether same-data experts have diverse errors.
"""
from evaluate import *
fams=[(101,f) for f in ['latent','mnar','jointfield','anchorcal','quantfield','pitfield','targetfield']]+[(102,f) for f in ['boundary','fingerprint','hierarchical','jointtree']]
base=load('jointfield',101);M=[base.P100.to_numpy()]
for stage,fam in fams:
    a=load(fam,stage)
    if a is None:continue
    assert np.array_equal(a.idx,base.idx) and np.array_equal(a.seed,base.seed)
    for col in a:
        if col not in ['idx','seed','fold','y','P100']:M.append(a[col].to_numpy())
P=np.column_stack(M);y=base.y.to_numpy();be=abs(y-P[:,0]);lo=P.min(1);hi=P.max(1);loss=np.abs(y-np.clip(y,lo,hi));best=np.abs(P-y[:,None]).min(1)
m=get_masks(d.iloc[base.idx]);res=[]
for seg,k in m.items():
    res.append({'segment':seg,'n_unique':int(k.sum()/2),'n_experts_including_P100':P.shape[1],
    'P100_mae':be[k].mean(),'oracle_expert_mae':best[k].mean(),'oracle_hull_mae':loss[k].mean(),
    'outside_hull_fraction':np.mean((y[k]<lo[k])|(y[k]>hi[k])),
    'outside_hull_loss_share':loss[k].sum()/be[k].sum(),
    'median_spread':np.median(hi[k]-lo[k]),'P100_loss_share':be[k].sum()/be.sum()})
r=pd.DataFrame(res);r.to_csv(ROOT/'deliverables/P102/P102_oracle_diagnostics.csv',index=False)
print(r.to_string(index=False))
