"""Audit P110 imported OOF and CDF against official data and frozen P106 registry."""
import os,sys,json,hashlib
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'deliverables/P110'))
from p110_fresh_cdf import *
OUT=ROOT/'deliverables/P111'
d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
assert hashlib.sha256((ROOT/'artifacts/data/train.csv').read_bytes()).hexdigest()==SHA
jobs=json.loads((ROOT/'deliverables/P106/group_folds.json').read_text());base=pd.read_csv(ROOT/'deliverables/P106/P106_grouped_oof.csv').set_index('idx')
refs=[];audits=[];allcdf=[]
for j in jobs:
 f=j['fold'];it=np.array(j['train_idx']);iv=np.array(j['valid_idx']);p=ROOT/f'p111_work/p110_import/p110_fresh_group{f}'
 assert not set(d.iloc[it].seller_id)&set(d.iloc[iv].seller_id)
 r=pd.read_csv(p/'oof.csv');assert np.array_equal(r.idx,iv) and np.array_equal(r.id,d.iloc[iv].id) and np.allclose(r.y,d.iloc[iv].discount,atol=1e-12,rtol=0) and (r.fold==f).all()
 rep=json.loads((p/'result.json').read_text());assert rep['status']=='complete_new_model_not_historical_parity' and rep['split']=='group' and rep['fold']==f and rep['train_sha256']==SHA
 assert rep['cal_global']['success'] and rep['cal_context']['success']
 for k,m in rep['mae'].items():assert abs(abs(r.y-r[k]).mean()-m)<1e-11
 assert np.max(abs(r.P106.to_numpy()-base.loc[iv].pool_control.to_numpy()))<1e-11
 with np.load(p/'fresh_cdf.npz',allow_pickle=False) as z:
  assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv) and np.allclose(z['grid'],GRID)
  dat={k:z[k] for k in z.files};levels=z['levels']
 raw={k:dat['raw_'+k] for k in ['p0','pm','q','lo','hi','amount']}
 vi,ui=knots(raw,levels)
 assert np.max(abs(quant(vi,ui,.5)-r.fresh_raw))<1e-8
 assert np.max(abs(quant(vi,ui,expit(-dat['a_context']/dat['b_context']))-r.fresh_context))<1e-8
 assert np.max(abs(quant(vi,ui,expit(-dat['a_global']/dat['b_global']))-r.fresh_global))<1e-8
 for k in ('F_raw','F_global','F_context'):
  F=dat[k];assert F.shape==(len(iv),len(GRID)) and np.isfinite(F).all() and (np.diff(F,axis=1)>=-1e-9).all() and F.min()>=-1e-9 and F.max()<=1+1e-9 and np.allclose(F[:,-1],1)
 assert np.max(abs(dat['F_raw'][:,0]-raw['p0']))<1e-8 and np.max(abs(dat['F_raw'][:,1]-(raw['p0']+(1-raw['p0'])*raw['pm'])))<1e-8
 assert np.max(abs(apply(dat['F_raw'],dat['a_context'],dat['b_context'])-dat['F_context']))<1e-8
 assert np.max(abs(apply(dat['F_raw'],dat['a_global'],dat['b_global'])-dat['F_global']))<1e-8
 with np.load(ROOT/f'p106_work/group_cdf_{f}.npz',allow_pickle=False) as c:
  assert np.array_equal(c['it'],it) and np.array_equal(c['iv'],iv) and np.allclose(c['grid'],GRID);F106=c['pool_control'].astype(float)
 P=.5*(F106+dat['F_context'])
 err=float(np.max(abs(median(P)-r.fresh_context_P106_pool)));assert err<1e-8
 registry=json.loads((p/'inner_registry.json').read_text());assert len(registry)==3
 zi={k:np.full((len(it),)+v.shape[1:],np.nan) for k,v in raw.items()};index={idx:j for j,idx in enumerate(it)};covered=[]
 for i,jj in enumerate(registry,1):
  a,b=np.array(jj['train_idx']),np.array(jj['valid_idx']);assert len(set(a)&set(b))==0 and np.array_equal(np.sort(np.r_[a,b]),np.sort(it))
  assert not set(d.iloc[a].seller_id)&set(d.iloc[b].seller_id)
  with np.load(p/f'inner_{i}.npz',allow_pickle=False) as inner:
   assert np.array_equal(inner['train_idx'],a) and np.array_equal(inner['idx'],b) and np.array_equal(inner['levels'],levels)
   pos=np.array([index[x] for x in b]);covered.extend(b.tolist())
   for k in zi:zi[k][pos]=inner[k]
 assert np.array_equal(np.sort(covered),np.sort(it));assert all(np.isfinite(v).all() for v in zi.values())
 V,U2=knots(zi,levels);l,rr=interval(V,U2,d.iloc[it].discount.to_numpy());pit_error=max(np.max(abs(l-dat['pit_left'])),np.max(abs(rr-dat['pit_right'])));assert pit_error<1e-8
 r['seller_id']=d.iloc[iv].seller_id.to_numpy();refs.append(r)
 allcdf.append((iv,dat['F_raw'],dat['F_context'],F106,P))
 audits.append(dict(fold=f,n=len(iv),inner_n=len(it),n_seller_overlap=0,n_inner_splits=3,pool_replay_max_abs=err,pit_replay_max_abs=float(pit_error),status='pass'))
 print('audit',f,audits[-1],flush=True)
r=pd.concat(refs,ignore_index=True).sort_values('idx').reset_index(drop=True);assert np.array_equal(r.idx,np.arange(5000));r.to_csv(OUT/'P110_FULL_OOF.csv',index=False);pd.DataFrame(audits).to_csv(OUT/'P110_INTEGRITY.csv',index=False)
# Pre-specified paired cluster bootstrap (all row losses first, cluster by seller).
def boot(x,g):
 t=pd.DataFrame(dict(seller=x.seller_id.to_numpy(),g=g,n=1)).groupby('seller').sum()
 a=t.g.to_numpy();n=t.n.to_numpy();N=len(a);rng=np.random.default_rng(110111);vals=[]
 for _ in range(50):
  z=rng.integers(0,N,(100,N));vals.extend(a[z].sum(1)/n[z].sum(1))
 return np.quantile(vals,[.025,.975])
rows=[]
for c in ['fresh_raw','fresh_global','fresh_context','fresh_raw_context_pool','fresh_context_P106_pool']:
 for scope,x in [('all',r),('pilot',r[r.fold.isin([1,3])]),('extension',r[r.fold.isin([2,4,5])])]:
  g=abs(x.y-x.P106)-abs(x.y-x[c]);lo,hi=boot(x,g);rows.append(dict(scope=scope,model=c,n=len(x),mae=abs(x.y-x[c]).mean(),control=abs(x.y-x.P106).mean(),gain=g.mean(),ci_lo=lo,ci_hi=hi,folds_won=int((g.groupby(x.fold).mean()>0).sum())))
pd.DataFrame(rows).to_csv(OUT/'P110_BOOTSTRAP.csv',index=False)
print(pd.DataFrame(rows).query("scope=='all'").to_string(index=False))
# Disjoint segments and descriptive broad populations.
S=np.where(d.km.isna(),'km_absent',np.where(d.reg_year.le(2007),'old_known','other_known'))
seg=pd.Series(S+'__'+np.where(d.price_firm.eq(1),'firm','neg')+'__'+d.seller_type.astype(str),index=r.index)
masks=[(s,seg.eq(s).to_numpy()) for s in sorted(seg.unique())]
masks.extend([('km_absent',d.km.isna().to_numpy()),('old_known',(d.km.notna()&d.reg_year.le(2007)).to_numpy()),('firm',d.price_firm.eq(1).to_numpy()),('neg',d.price_firm.eq(0).to_numpy()),('all',np.ones(len(d),bool))])
g0=np.abs(r.y-r.P106).to_numpy();g1=np.abs(r.y-r.fresh_context_P106_pool).to_numpy();rows=[]
for s,m in masks:
 x=r[m];g=g0[m]-g1[m];lo,hi=boot(x,g);rows.append(dict(segment=s,n=int(m.sum()),control=g0[m].mean(),pool=g1[m].mean(),gain=g.mean(),global_contribution=g.sum()/len(r),ci_lo=lo,ci_hi=hi))
segs=pd.DataFrame(rows).sort_values('global_contribution',ascending=False);segs.to_csv(OUT/'P110_SEGMENTS.csv',index=False);print(segs.to_string(index=False))
# CRPS (left-rule over continuous intervals); Brier at 0 and .3 on aligned CDFs.
crow=[]
for iv,raw,ctx,b,p in allcdf:
 y=d.iloc[iv].discount.to_numpy();Y=(y[:,None]<=GRID).astype(float)
 for name,F in [('fresh_raw',raw),('fresh_context',ctx),('P106',b),('pool',p)]:
  err=(F-Y)**2
  crow.append(dict(fold=int(r.iloc[iv].fold.iloc[0]),model=name,n=len(iv),crps_left=np.sum(err[:,:-1]*np.diff(GRID),axis=1).mean(),brier_zero=err[:,0].mean(),brier_low=err[:,1].mean()))
pd.DataFrame(crow).to_csv(OUT/'P110_PROPER_SCORE.csv',index=False)
