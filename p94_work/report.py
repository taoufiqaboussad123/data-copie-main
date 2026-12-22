import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys,glob
sys.path.insert(0,'deliverables/P93')
from p92_advanced_spatial_hurdle import bootstrap
import pandas as pd,numpy as np
d=pd.read_csv('artifacts/data/train.csv')
a=pd.concat([pd.read_csv(q).assign(seed=int(q.split('/')[-1].split('_')[0])) for q in glob.glob('p94_work/844*.csv')])
b=pd.concat([pd.read_csv(q).assign(seed=int(q.split('/')[-1].split('_')[1])) for q in glob.glob('p94_work/spatial_844*.csv')])
c=pd.concat([pd.read_csv(q).assign(seed=int(q.split('/')[-1].split('_')[1])) for q in glob.glob('p94_work/pool_844*.csv')])
e=pd.concat([pd.read_csv(q).assign(seed=int(q.split('/')[-1].split('_')[1])) for q in glob.glob('p94_work/direct_844*.csv')])
assert len(a)==len(b)==len(c)==len(e)==10000
a=a.merge(b[['idx','seed','geo_pool','geo_hgb_pool','geo_small','geo_full','geo_param']],on=['idx','seed'],validate='one_to_one').merge(c[['idx','seed','P93_AUX']+[k for k in c if k.startswith('cdf_')]],on=['idx','seed'],validate='one_to_one').merge(e[['idx','seed','direct0.12','direct0.5','direct1.5']],on=['idx','seed'],validate='one_to_one')
a=a.sort_values(['seed','idx']).reset_index(drop=True);assert np.array_equal(np.tile(d.discount.to_numpy(),2),a.y)
m=d.km.iloc[a.idx].isna().to_numpy();p=a.P93;y=a.y
a['point_uniform']=.5*p+.25*a.newpool+.25*a.geo_pool
a['point_missing']=np.where(m,.5*p+.5*a.newpool,.5*p+.25*a.newpool+.25*a.geo_pool)
a['P94']=.5*a.point_missing+.5*a.cdf_segment
a['id']=d.id.iloc[a.idx].to_numpy()
base=np.abs(y-p)
cols=[k for k in a if k not in ['idx','seed','fold','y','id']]
rows=[]
for k in cols:
 g=base-np.abs(y-a[k])
 for seed in ['pooled',84471613,84471614]:
  ix=np.ones(len(a),bool) if seed=='pooled' else a.seed.eq(seed).to_numpy()
  z=pd.DataFrame({'idx':a.idx[ix],'g':g[ix]}).groupby('idx').g.mean()
  lo,hi=bootstrap(z.to_numpy(),d.seller_id.to_numpy())
  rows.append(dict(model=k,seed=seed,mae=float(np.abs(y[ix]-a.loc[ix,k]).mean()),gain_vs_P93=float(g[ix].mean()),lo=float(lo),hi=float(hi),wins=int((g[ix].groupby([a.seed[ix],a.fold[ix]]).mean()>0).sum())))
res=pd.DataFrame(rows);res.to_csv('deliverables/P94_RESULTS.csv',index=False)
folds=[]
for (seed,f),aa in a.groupby(['seed','fold']):
 for k in cols:folds.append(dict(seed=seed,fold=f,model=k,mae=float(np.abs(aa.y-aa[k]).mean()),gain_vs_P93=float((np.abs(aa.y-aa.P93)-np.abs(aa.y-aa[k])).mean())))
pd.DataFrame(folds).to_csv('deliverables/P94/P94_fold_results.csv',index=False)
for seed,aa in a.groupby('seed'):aa[['idx','id','fold','y','T4','P92','P93','P94','newpool','geo_pool','point_missing','cdf_segment']].to_csv(f'deliverables/P94/oof_{seed}.csv',index=False)
g=base-np.abs(y-a.P94)
segs={'km_absent':m,'km_present':~m,'ancien_negociable_km_absent':m&(d.reg_year.iloc[a.idx].to_numpy()<=2011)&(d.price_firm.iloc[a.idx].to_numpy()==0),'particulier':d.seller_type.iloc[a.idx].eq('private').to_numpy(),'dealer':d.seller_type.iloc[a.idx].eq('dealer').to_numpy(),'firm':d.price_firm.iloc[a.idx].eq(1).to_numpy(),'negotiable':d.price_firm.iloc[a.idx].eq(0).to_numpy(),'zero':y==0,'atom03':y==.3,'tail':y>.3}
S=[]
for k,ix in segs.items():
 S.append(dict(segment=k,n=int(ix.sum()/2),mae_P93=float(base[ix].mean()),mae_P94=float(np.abs(y[ix]-a.P94[ix]).mean()),gain=float(g[ix].mean())))
pd.DataFrame(S).to_csv('deliverables/P94/P94_segments.csv',index=False)
print(res.query("model in ['T4','P92','P93','P94','point_uniform','point_missing','cdf_segment','cdf_uniform','newpool','geo_pool','direct0.5']").round(6).to_string(index=False))
print(pd.DataFrame(S).round(6).to_string(index=False))
pooled=a.groupby('idx')[['y','T4','P92','P93','P94']].mean();print('mean predictions across seeds:',(pooled.drop(columns='y').sub(pooled.y,axis=0).abs()).mean().to_dict())
