"""Descriptive label-informed oracle offset budget; not deployable predictions.
Frozen strata defined by observed covariates and archived OOF point predictions.
Quantifies what correction of group-level median residual alone could yield.
"""
from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1]
D=R/'artifacts/data/train.csv'
d=pd.read_csv(D,usecols=['id','discount','seller_id','seller_type','price_firm','km','reg_year','price_mad'])
rows=[]
for seed in (84471613,84471614):
    a=pd.read_csv(R/f'deliverables/P104/oof_P104_{seed}.csv')
    assert a.idx.is_unique and len(a)==len(d)
    q=d.iloc[a.idx];assert np.array_equal(a.id,q.id) and np.allclose(a.y,q.discount)
    a['seed']=seed
    for k in ['seller_type','price_firm','km','reg_year','price_mad','seller_id']:a[k]=q[k].to_numpy()
    rows.append(a)
r=pd.concat(rows,ignore_index=True);r['p']=r.P103T_P104;r['priority']=r.price_firm.eq(0)&r.km.notna()
r['regime']=np.where(r.price_firm.eq(1),'firm',np.where(r.seller_type.eq('dealer'),'dealer','private')+np.where(r.km.isna(),'_km_missing','_km_known'))
r['pbin']=pd.cut(r.p,[-1,.300001,2,5,8,12,16,24,100],include_lowest=True).astype(str)
r['agebin']=pd.cut(2019-r.reg_year,[0,7,12,18,100],include_lowest=True).astype(str)
p=r.price_mad.to_numpy();p=np.where(p<1000,p*1000,p)
r['pricebin']=pd.cut(p,[0,60000,100000,160000,250000,1e10],include_lowest=True).astype(str)
r['residual']=r.y-r.p;r['abs_error']=abs(r.residual)
out=[];details=[]
# Every group has one constant offset. As the strata are refined, the oracle
# becomes more optimistic; do not claim an achievable or global upper bound.
for name,cols in [('regime',['regime']),('regime_prediction',['regime','pbin']),('regime_prediction_age',['regime','pbin','agebin']),('regime_prediction_price',['regime','pbin','pricebin'])]:
    pred=r.p.copy()
    for key,z in r.groupby(cols,observed=True):
        # Suppress unstable cells (<30 distinct observations) to make the
        # oracle more informative; these cells are explicitly unmodified.
        delta=z.residual.median() if z.idx.nunique()>=30 else 0.
        pred.loc[z.index]=np.maximum(0,z.p+delta)
        details.append(dict(scheme=name,cell=str(key),n_unique=z.idx.nunique(),n=len(z),offset=delta,mae=z.abs_error.mean(),oracle_mae=abs(z.y-pred.loc[z.index]).mean()))
    for scope,b in [('all',np.ones(len(r),bool)),('priority',r.priority),('other',~r.priority)]:
        z=r[b];e=abs(z.y-pred[b]);out.append(dict(scheme=name,scope=scope,n_unique=z.idx.nunique(),n=len(z),base_mae=z.abs_error.mean(),oracle_mae=e.mean(),oracle_gain=z.abs_error.mean()-e.mean(),global_contribution=(z.abs_error-e).sum()/len(r)))
a=pd.DataFrame(out);a.to_csv(R/'deliverables/P127/P127_ORACLE_BUDGET.csv',index=False)
pd.DataFrame(details).to_csv(R/'deliverables/P127/P127_ORACLE_CELLS.csv',index=False)
print(a.to_string(index=False))
