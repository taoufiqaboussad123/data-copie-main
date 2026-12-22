from pathlib import Path
import sys
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'p114_work'))
from run import ci,d
import numpy as np,pandas as pd
O=R/'deliverables/P116';D=R/'p116_work'
r=pd.read_csv(O/'P116_OOF.csv').sort_values('idx').reset_index(drop=True)
old=pd.read_csv(R/'deliverables/P111/P111_FULL_OOF.csv').sort_values('idx').reset_index(drop=True)
assert np.array_equal(r.idx,np.arange(5000)) and np.array_equal(r.idx,old.idx) and np.array_equal(r.id,old.id) and np.allclose(r.y,old.y) and np.array_equal(r.fold,old.fold)
r['P111_best']=old.risk_interact_pool
r.to_csv(O/'P116_FULL_COMPARISON.csv',index=False)
stats=[]
for k in ['P106','fresh_context_P106_pool','P111_best']:
 g=abs(r.y-r[k])-abs(r.y-r.nonlinear_pool);lo,hi=ci(r,g)
 stats.append(dict(reference=k,mae_reference=abs(r.y-r[k]).mean(),mae=abs(r.y-r.nonlinear_pool).mean(),gain=g.mean(),ci_lo=lo,ci_hi=hi,folds_won=int((g.groupby(r.fold).mean()>0).sum())))
a=pd.DataFrame(stats);a.to_csv(O/'P116_COMPARISONS.csv',index=False);print(a.to_string(index=False))
f=d.price_firm.eq(1);p=d.seller_type.eq('private');m=d.km.isna()
seg=[]
for name,mask in [('all',np.ones(len(r),bool)),('firm',f),('negotiable',~f),('dealer_flex',~f&~p),('private_flex',~f&p),('km_absent',m),('old_known',d.reg_year.le(2007)&~m),('neg_dealer_missing',~f&~p&m),('neg_private_missing',~f&p&m)]:
 z=r[mask];g=abs(z.y-z.fresh_context_P106_pool)-abs(z.y-z.nonlinear_pool);lo,hi=ci(z,g)
 seg.append(dict(segment=name,n=len(z),control=abs(z.y-z.fresh_context_P106_pool).mean(),mae=abs(z.y-z.nonlinear_pool).mean(),gain=g.mean(),global_contribution=g.sum()/len(r),ci_lo=lo,ci_hi=hi))
a=pd.DataFrame(seg);a.to_csv(O/'P116_SEGMENTS.csv',index=False);print(a.to_string(index=False))
rows=[]
for f in range(1,6):
 with np.load(D/f'cdf_{f}.npz') as z:iv=z['iv'];grid=z['grid'];F=z['F'].astype(float)
 with np.load(R/f'p111_work/p110_import/p110_fresh_group{f}/fresh_cdf.npz') as z:
  assert np.array_equal(z['iv'],iv) and np.array_equal(z['grid'],grid);Fc=z['F_context']
 with np.load(R/f'p106_work/group_cdf_{f}.npz') as z:
  assert np.array_equal(z['iv'],iv);G=z['pool_control'].astype(float)
 y=d.iloc[iv].discount.to_numpy();Y=(y[:,None]<=grid[None,:]+1e-10).astype(float)
 for name,z in [('P106',G),('P110_context',Fc),('P110_pool',.5*(G+Fc)),('P116_nonlinear',F),('P116_pool',.5*(G+F))]:
  E=(Y-z)**2
  rows.append(dict(fold=f,model=name,n=len(iv),crps_left=(E[:,:-1]*np.diff(grid)).sum(1).mean(),brier_zero=E[:,0].mean(),brier_low=E[:,1].mean()))
a=pd.DataFrame(rows);a.to_csv(O/'P116_PROPER_SCORES.csv',index=False)
print(a.groupby('model').apply(lambda x: pd.Series({k:np.average(x[k],weights=x.n) for k in ['crps_left','brier_zero','brier_low']}),include_groups=False).to_string())
