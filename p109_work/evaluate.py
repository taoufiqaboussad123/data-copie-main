"""Aggregate P109 route frozen after P108 pilot. Audit alignment and CDFs."""
from pathlib import Path
import pandas as pd,numpy as np,json
ROOT=Path(__file__).resolve().parents[1];out=ROOT/'deliverables/P109'
d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=['id','seller_id','discount','price_firm','km','reg_year'])
base=pd.read_csv(ROOT/'deliverables/P106/P106_grouped_oof.csv').set_index('idx')
jobs=json.loads((ROOT/'deliverables/P106/group_folds.json').read_text());rs=[];segments=[]
for j in jobs:
 f=j['fold'];it,iv=np.array(j['train_idx']),np.array(j['valid_idx'])
 folder='p108_work' if f in [1,3] else 'p109_work'
 r=pd.read_csv(ROOT/f'{folder}/group_{f}.csv')
 assert np.array_equal(r.idx,iv) and np.array_equal(r.id,d.iloc[iv].id) and np.allclose(r.y,d.iloc[iv].discount)
 assert not set(d.iloc[it].seller_id)&set(d.iloc[iv].seller_id)
 assert np.allclose(r.P106,base.loc[iv].pool_control)
 v=d.iloc[iv].reset_index(drop=True);m=(v.km.notna()&v.reg_year.le(2007))|(v.km.isna()&v.price_firm.eq(0));pred=np.where(m,r.boost_crps_pool,r.P106)
 if f not in [1,3]:assert np.array_equal(m,r['mask']) and np.allclose(pred,r.P109)
 r['mask']=m;r['P109']=pred;r['seller_id']=v.seller_id
 with np.load(ROOT/f'{folder}/group_cdf_{f}.npz') as z:
  assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv);F=z['boost_crps']
  assert np.isfinite(F).all() and np.min(np.diff(F,axis=1))>=-1e-6
 for name,mask in [('all',np.ones(len(r),bool)),('old_known',v.km.notna()&v.reg_year.le(2007)),('missing_neg',v.km.isna()&v.price_firm.eq(0)),('route',m),('unchanged',~m)]:
  e=abs(r.y-r.P106);g=e-abs(r.y-r.P109)
  segments.append(dict(fold=f,segment=name,n=int(mask.sum()),mae_control=e[mask].mean(),mae_route=abs(r.y-r.P109)[mask].mean(),gain=g[mask].mean(),global_contribution=g[mask].sum()/len(r)))
 rs.append(r[['idx','id','seller_id','fold','y','P106','boost_crps','boost_crps_pool','mask','P109']])
r=pd.concat(rs,ignore_index=True).sort_values('idx');assert np.array_equal(r.idx,np.arange(5000));assert np.isfinite(r[['P106','P109','boost_crps']]).all().all()
r.to_csv(out/'P109_GROUP_OOF.csv',index=False);pd.DataFrame(segments).to_csv(out/'P109_SEGMENTS.csv',index=False)
def boot(s):
 g=abs(s.y-s.P106)-abs(s.y-s.P109);t=pd.DataFrame(dict(seller=s.seller_id,g=g,n=1)).groupby('seller').sum();a=t.g.to_numpy();n=t.n.to_numpy();N=len(a);rng=np.random.default_rng(109);vals=[]
 for _ in range(50):
  z=rng.integers(0,N,(100,N));vals.extend(a[z].sum(1)/n[z].sum(1))
 return np.quantile(vals,[.025,.975])
rows=[]
for k,s in [*r.groupby('fold'),('pilot',r[r.fold.isin([1,3])]),('extension',r[r.fold.isin([2,4,5])]),('all',r)]:
 g=abs(s.y-s.P106)-abs(s.y-s.P109);lo,hi=boot(s);rows.append(dict(scope=k,n=len(s),n_route=int(s['mask'].sum()),control=abs(s.y-s.P106).mean(),P109=abs(s.y-s.P109).mean(),gain=g.mean(),ci_lo=lo,ci_hi=hi))
a=pd.DataFrame(rows);a.to_csv(out/'P109_RESULTS.csv',index=False);print(a.to_string(index=False))
print('overall segment table')
print(pd.DataFrame(segments).query("segment!='all'").to_string(index=False))
