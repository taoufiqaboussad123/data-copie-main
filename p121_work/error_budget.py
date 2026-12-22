"""P104 error budget using each unique observation equally, across 2 seeds."""
from pathlib import Path
import pandas as pd,numpy as np
R=Path(__file__).resolve().parents[1]
d=pd.read_csv(R/'artifacts/data/train.csv',usecols=['id','seller_id','discount','price_firm','seller_type','km','reg_year'])
r=[]
for s in [84471613,84471614]:
    a=pd.read_csv(R/f'deliverables/P104/oof_P104_{s}.csv');assert a.idx.is_unique and (d.iloc[a.idx].id.values==a.id.values).all()
    assert np.allclose(a.y,d.iloc[a.idx].discount)
    a['abs_err']=abs(a.y-a.P103T_P104);a['signed']=a.y-a.P103T_P104;r.append(a)
r=pd.concat(r).groupby('idx')[['abs_err','signed']].mean().join(d)
f=r.price_firm.eq(1);p=r.seller_type.eq('private');m=r.km.isna()
masks={'firm':f,'dealer_flex_km_known':~f&~p&~m,'dealer_flex_km_missing':~f&~p&m,'private_flex_km_known':~f&p&~m,'private_flex_km_missing':~f&p&m}
out=[]
for k,b in masks.items():
    z=r[b];out.append(dict(segment=k,n=len(z),mae=z.abs_err.mean(),share_total_loss=z.abs_err.sum()/r.abs_err.sum(),gain_if_10pct_local_error=z.abs_err.sum()/len(r)*.1,local_reduction_to_bridge_public_gap=.35678*len(r)/len(z)))
assert sum(v['n'] for v in out)==5000
a=pd.DataFrame(out);a.to_csv(R/'deliverables/P121/P104_ERROR_BUDGET.csv',index=False);print(a.to_string(index=False))
