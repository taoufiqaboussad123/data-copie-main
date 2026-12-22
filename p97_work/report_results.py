import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import pandas as pd,numpy as np,sys
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'deliverables/P97'))
from p92_advanced_spatial_hurdle import bootstrap
d=pd.read_csv(R/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages');dest=R/'deliverables/P97';stats=[];folds=[];segments=[];allg=[]
seeds=[84471613,84471614]
for s in seeds:
 a=pd.concat([pd.read_csv(R/f'p97_work/kernel_{s}_{f}.csv') for f in range(1,6)]).sort_values('idx')
 assert np.array_equal(a.idx,np.arange(len(d)))
 ref=pd.read_csv(R/f'deliverables/P96/oof_{s}.csv').sort_values('idx');assert np.array_equal(ref.y,a.y) and np.allclose(ref.P96,a.P96,atol=1e-10)
 p=a.P96.to_numpy();y=a.y.to_numpy();mask=(d.seller_type.eq('private')&d.price_firm.eq(0)).to_numpy();v=np.where(mask,.75*p+.25*a['geo_mix_0.8_0'],p)
 a['P97']=v;a['id']=d.id.to_numpy();a['T4']=ref.T4.to_numpy()
 a[['idx','id','fold','y','T4','P96','geo_mix_0.8_0','P97']].to_csv(dest/f'oof_{s}.csv',index=False)
 g=abs(y-p)-abs(y-v);allg.append(g);lo,hi=bootstrap(g,d.seller_id)
 stats.append(dict(seed=s,T4=abs(y-a.T4).mean(),P96=abs(y-p).mean(),P97=abs(y-v).mean(),gain=g.mean(),lo=lo,hi=hi,wins=int((pd.Series(g).groupby(a.fold.to_numpy()).mean()>0).sum())))
 for f,z in a.groupby('fold'):
    folds.append(dict(seed=s,fold=f,n=len(z),P96=abs(z.y-z.P96).mean(),P97=abs(z.y-z.P97).mean(),gain=(abs(z.y-z.P96)-abs(z.y-z.P97)).mean()))
 for name,m in [('private_flex',mask),('other',~mask),('missing_km',d.km.isna().to_numpy()),('known_km',d.km.notna().to_numpy())]:
    segments.append(dict(seed=s,segment=name,n=int(m.sum()),P96=abs(y[m]-p[m]).mean(),P97=abs(y[m]-v[m]).mean(),gain=g[m].mean()))
stats=pd.DataFrame(stats);stats.to_csv(dest/'P97_RESULTS.csv',index=False);pd.DataFrame(folds).to_csv(dest/'P97_fold_results.csv',index=False);pd.DataFrame(segments).to_csv(dest/'P97_segments.csv',index=False)
g=np.mean(allg,axis=0);lo,hi=bootstrap(g,d.seller_id)
print(stats.to_string(index=False)); print('pooled',g.mean(),lo,hi,'MAE',stats.P97.mean());print(pd.DataFrame(segments).groupby('segment')[['n','P96','P97','gain']].mean().to_string())
# all exploration results: each model scored with the same baseline mix conventions.
r=[]
for mode in ['neural','kernel','moe_raw','moe_calibrated','moe_v2_calibrated','transfer']:
 a=[]
 for s in seeds:
    for f in range(1,6):
        z=pd.read_csv(R/f'p97_work/{mode}_{s}_{f}.csv');z['seed']=s;a.append(z)
 a=pd.concat(a,ignore_index=True);p=a.P96.to_numpy();y=a.y.to_numpy()
 for k in a.columns[4:-1]:
    if mode.startswith('moe') and not k.startswith('d'):continue
    for w in ([1.] if mode=='transfer' else [.15,.25,.5,1.]):
        v=(1-w)*p+w*a[k].to_numpy();g=abs(y-p)-abs(y-v)
        r.append(dict(method=mode,variant=k,weight=w,mae=abs(y-v).mean(),gain=g.mean(),wins=int((pd.Series(g).groupby([a.seed,a.fold]).mean()>0).sum())))
rr=pd.DataFrame(r).sort_values('mae');rr.to_csv(dest/'P97_exploratory_results.csv',index=False)
print(rr.groupby('method',sort=False).head(1).to_string(index=False))
