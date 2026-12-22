"""Reproduce disjoint MAE threshold budget on two P104T OOF seeds."""
from pathlib import Path
import pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parents[1]
d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=['id','discount','price_firm','seller_type','reg_year','km'])
bins=np.array([0,.3,1,3,5,8,12,16,20,30,40,100.]);rows=[]
Y=d.discount.to_numpy()
for s in [84471613,84471614]:
 f=pd.read_csv(ROOT/f'deliverables/P104/oof_P104_{s}.csv').sort_values('idx')
 assert np.array_equal(d.id,f.id) and np.allclose(f.y,Y)
 p=f.P103T_P104.to_numpy()
 for lo,hi in zip(bins[:-1],bins[1:]):
  for k,mask in [('all',np.ones(len(d),bool)),('km_absent',d.km.isna()),('old_known',d.km.notna()&d.reg_year.le(2007)),('other_known',d.km.notna()&d.reg_year.gt(2007))]:
   under=np.maximum(np.minimum(Y,hi)-np.maximum(p,lo),0)*mask
   over=np.maximum(np.minimum(p,hi)-np.maximum(Y,lo),0)*mask
   rows.append(dict(seed=s,segment=k,lo=lo,hi=hi,n=int(mask.sum()),under_global=under.mean(),over_global=over.mean(),contribution=(under+over).mean()))
r=pd.DataFrame(rows)
r.to_csv(ROOT/'deliverables/P108/P108_THRESHOLD_BUDGET_BY_SEED.csv',index=False)
q=r.groupby(['segment','lo','hi'])[['under_global','over_global','contribution']].mean().reset_index()
q.to_csv(ROOT/'deliverables/P108/P108_THRESHOLD_BUDGET.csv',index=False)
print(q[q.segment=='all'].to_string(index=False))
