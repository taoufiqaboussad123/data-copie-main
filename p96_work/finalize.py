import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'deliverables/P96'))
from market_models import *
from p92_advanced_spatial_hurdle import bootstrap
import hashlib,json
d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages');q=pd.read_csv(ROOT/'artifacts/data/test.csv',usecols=lambda c:c!='n_messages')
out=ROOT/'deliverables/P96'
stats=[];reps=[];segments=[];folds=[];gs=[]
for s in [84471613,84471614]:
    a=[]
    for f in range(1,6):
        x=pd.read_csv(ROOT/f'p96_work/mktcal_{s}_{f}.csv');h=pd.read_csv(ROOT/f'p96_work/hurdle_{s}_{f}.csv')
        assert x.idx.equals(h.idx) and x.y.equals(h.y)
        r=pd.read_csv(ROOT/f'deliverables/P95/oof_{s}.csv').set_index('idx').loc[x.idx]
        assert np.allclose(r.P95,x.P95,rtol=0,atol=1e-12) and np.array_equal(r.y,x.y) and np.array_equal(r.id,d.id.iloc[x.idx])
        p=combine(x.P95.to_numpy(),x.P94.to_numpy(),d.km.iloc[x.idx].isna().to_numpy(),x['log_reduced_6.0'].to_numpy(),x.ord_full.to_numpy(),x.focused_full.to_numpy(),h['full_1.0_0_mix95'].to_numpy())
        x=x[['idx','fold','y','P95','P94']].copy();x['id']=r.id.to_numpy();x['T4']=r.T4.to_numpy();x['P96']=p;a.append(x)
    a=pd.concat(a).sort_values('idx');assert np.array_equal(a.idx,np.arange(len(d)))
    a.to_csv(out/f'oof_{s}.csv',index=False);reps.append(a)
    y=a.y.to_numpy();g=(abs(a.y-a.P95)-abs(a.y-a.P96)).to_numpy();gs.append(g);lo,hi=bootstrap(g,d.seller_id)
    stats.append(dict(seed=s,T4=abs(y-a.T4).mean(),P94=abs(y-a.P94).mean(),P95=abs(y-a.P95).mean(),P96=abs(y-a.P96).mean(),gain=g.mean(),lo=lo,hi=hi,wins=int((pd.Series(g).groupby(a.fold.to_numpy()).mean()>0).sum())))
    for f,b in a.groupby('fold'):
        folds.append(dict(seed=s,fold=f,n=len(b),P95=abs(b.y-b.P95).mean(),P96=abs(b.y-b.P96).mean()))
    for name,mask in [('missing_km',d.km.isna().to_numpy()),('known_km_P94_gt_0.3',d.km.notna().to_numpy()&(a.P94.to_numpy()>.3)),('unchanged',d.km.notna().to_numpy()&(a.P94.to_numpy()<=.3))]:
        b=a[mask];segments.append(dict(seed=s,segment=name,n=len(b),P95=abs(b.y-b.P95).mean(),P96=abs(b.y-b.P96).mean(),gain=g[mask].mean()))
g=np.mean(gs,axis=0);lo,hi=bootstrap(g,d.seller_id);stat=pd.DataFrame(stats);stat.to_csv(out/'P96_RESULTS.csv',index=False);pd.DataFrame(folds).to_csv(out/'P96_fold_results.csv',index=False);pd.DataFrame(segments).to_csv(out/'P96_segments.csv',index=False)
print(stat.to_string(index=False),flush=True);print('pooled:',g.mean(),lo,hi,'score',stat.P96.mean(),flush=True);print(pd.DataFrame(segments).to_string(index=False),flush=True)
assert (stat.gain>0).all() and lo>0 and stat.wins.sum()>=8
A=[np.load(ROOT/f'p95_work/testfeatures_{k}.npz') for k in range(5)];B=[np.load(ROOT/f'p96_work/test_market_{k}.npz') for k in range(5)]
for a,b in zip(A,B):
    for key in ('it','iv','id'):assert np.array_equal(a[key],b[key])
for a in A[:4]:
    assert not set(d.seller_id.iloc[a['it']])&set(d.seller_id.iloc[a['iv']])
ii=np.concatenate([a['iv'] for a in A[:4]]);order=np.argsort(ii);assert np.array_equal(ii[order],np.arange(len(d)))
assert np.array_equal(A[4]['id'],q.id.to_numpy(str))
C=np.concatenate([a['C'] for a in A[:4]])[order];p=np.concatenate([a['p'] for a in A[:4]])[order];M=np.concatenate([b['M'] for b in B[:4]])[order]
D=A[4]['C'];pv=A[4]['p'];Mq=B[4]['M'];z=np.load(ROOT/'artifacts/research/submission12/run1.npz');assert np.array_equal(z['id'],q.id.to_numpy(str));assert np.allclose(z['T4'],.5*(z['T3']+z['S11']),rtol=0,atol=1e-10)
P94=pd.read_csv(ROOT/'deliverables/P94_candidate_not_submitted.csv');P95=pd.read_csv(ROOT/'deliverables/P95_candidate_not_submitted.csv');assert P94.id.equals(q.id) and P95.id.equals(q.id)
pred,*_=final_predict(C,d.discount.to_numpy(),p,D,pv,z['T4'],P94.discount.to_numpy(),P95.discount.to_numpy(),M,Mq,q.km.isna().to_numpy())
assert np.isfinite(pred).all() and np.all((pred>=0)&(pred<=100));assert q.id.equals(pd.read_csv(ROOT/'artifacts/data/sample_submission.csv').id)
dest=ROOT/'deliverables/P96_candidate_not_submitted.csv';pd.DataFrame({'id':q.id,'discount':pred}).to_csv(dest,index=False)
info={'mean_gain':float(g.mean()),'lo':float(lo),'hi':float(hi),'mae':float(stat.P96.mean()),'fold_wins':int(stat.wins.sum()),'test_n':len(q),'test_min':float(pred.min()),'test_max':float(pred.max()),'changed':int((abs(pred-P95.discount)>1e-10).sum()),'mean_abs_change':float(abs(pred-P95.discount).mean()),'sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'status':'exploratory; not submitted'}
(out/'results.json').write_text(json.dumps(info,indent=2));print(info,flush=True)
