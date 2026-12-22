"""P95 reproducible sklearn surrogate nested calibration. No exact T4 recreation.
No Kaggle submission; local validation and optional local candidate only.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import argparse,hashlib,json
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from sklearn.model_selection import GroupKFold
from p95_core import feats,median
from tail_specialist import fit_distribution
from anchor import ord_anchor
from p92_advanced_spatial_hurdle import bootstrap,SHA,SEEDS

def combine(p94,missing,tail,ordp):
    return np.where(missing,.6*p94+.4*tail,np.where(p94>.3,.6*p94+.4*ordp,p94))

def final_predict(C,y,p,D,pv,T4,p94,missing):
    tail=median(fit_distribution(C,y,p,D,pv,'log',weight=3.))
    ordp=ord_anchor(C,y,p,D,pv,{'blend':.5*(T4+p94)})['blend1.0']
    return combine(p94,missing,tail,ordp),tail,ordp

def make_features(d,q,it,iv,cachepath):
    # Optional cache can only be reused if its train and query indices/ids match.
    if cachepath.exists():
        with np.load(cachepath,allow_pickle=False) as z:
            assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv)
            assert np.array_equal(z['id'],q.id.to_numpy(str))
            return z['C'].copy(),z['p'].copy()
    A,C,p=feats(d.iloc[it],q)
    np.savez_compressed(cachepath,it=it,iv=iv,id=q.id.to_numpy(str),C=C,p=p)
    return C,p

def crossfit(d,it,cache,prefix):
    ps=[];Cs=[];ids=[]
    for k,(a,b) in enumerate(GroupKFold(4).split(it,groups=d.seller_id.iloc[it])):
        ia,ib=it[a],it[b];assert not set(d.seller_id.iloc[ia])&set(d.seller_id.iloc[ib])
        C,p=make_features(d,d.iloc[ib],ia,ib,cache/f'{prefix}_inner_{k}.npz')
        ps.append(p);Cs.append(C);ids.append(ib)
    ii=np.concatenate(ids);order=np.argsort(ii)
    assert np.array_equal(ii[order],np.sort(it))
    return np.concatenate(Cs)[order],np.concatenate(ps)[order]

def evaluate(args):
    root,refdir,out,seed,f=args;d=pd.read_csv(root/'data/train.csv',usecols=lambda c:c!='n_messages')
    with np.load(root/f'research/campagne_p83_quater_reprise/fold_{seed}_{f}.npz',allow_pickle=False) as z:
        it,iv,T4=z['train_idx'].copy(),z['idx'].copy(),z['T4'].copy()
        assert np.array_equal(z['id'],d.id.iloc[iv].to_numpy(str))
        assert np.allclose(T4,.5*(z['S11']+z['T3']),rtol=0,atol=1e-10)
    assert len(it)==4000 and len(iv)==1000 and not np.intersect1d(it,iv).size
    ref=pd.read_csv(refdir/f'oof_{seed}.csv').set_index('idx').loc[iv]
    assert np.array_equal(ref.id.to_numpy(),d.id.iloc[iv].to_numpy())
    assert np.array_equal(ref.y.to_numpy(),d.discount.iloc[iv].to_numpy())
    assert np.allclose(ref.T4,T4,rtol=0,atol=1e-10)
    p94=ref.P94.to_numpy();cache=out/'cache';prefix=f'{seed}_{f}'
    C,p=crossfit(d,it,cache,prefix);q=d.iloc[iv];D,pv=make_features(d,q,it,iv,cache/f'{prefix}_outer.npz')
    y=d.discount.iloc[np.sort(it)].to_numpy();yv=d.discount.iloc[iv].to_numpy()
    P95,tail,ordp=final_predict(C,y,p,D,pv,T4,p94,q.km.isna().to_numpy())
    assert np.isfinite(P95).all()
    a=pd.DataFrame(dict(idx=iv,id=q.id.to_numpy(),fold=f,y=yv,T4=T4,P94=p94,P95=P95,tail=tail,ordinal=ordp))
    print(seed,f,'P95',abs(yv-P95).mean(),flush=True)
    return seed,f,a

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,required=True,help='official data + P83 archives')
    ap.add_argument('--p94-oof-dir',type=Path,required=True,help='P94 package folder containing both OOF CSVs')
    ap.add_argument('--p94-candidate',type=Path,help='P94 candidate CSV required only with --predict')
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--predict',action='store_true')
    args=ap.parse_args();root=args.root.resolve();refdir=args.p94_oof_dir.resolve();out=args.output.resolve()
    if args.predict and not args.p94_candidate:ap.error('--predict requires --p94-candidate')
    assert hashlib.sha256((root/'data/train.csv').read_bytes()).hexdigest()==SHA
    d=pd.read_csv(root/'data/train.csv',usecols=lambda c:c!='n_messages');assert len(d)==5000 and d.id.is_unique
    out.mkdir(parents=True,exist_ok=False);(out/'cache').mkdir()
    jobs=[(root,refdir,out,seed,f) for seed in SEEDS for f in range(1,6)]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:res=list(ex.map(evaluate,jobs))
    stat=[];gs=[]
    for seed in SEEDS:
        a=pd.concat([r for s,f,r in res if s==seed]).sort_values('idx')
        assert np.array_equal(a.idx,np.arange(len(d))) and np.array_equal(a.id,d.id)
        a.to_csv(out/f'oof_{seed}.csv',index=False)
        g=(abs(a.y-a.P94)-abs(a.y-a.P95)).to_numpy();gs.append(g)
        lo,hi=bootstrap(g,d.seller_id.to_numpy())
        stat.append(dict(seed=int(seed),P94=float(abs(a.y-a.P94).mean()),P95=float(abs(a.y-a.P95).mean()),gain=float(g.mean()),
            lo=float(lo),hi=float(hi),wins=int((pd.Series(g).groupby(a.fold.to_numpy()).mean()>0).sum())))
    g=np.mean(gs,axis=0);lo,hi=bootstrap(g,d.seller_id.to_numpy())
    info=dict(seeds=stat,mean_gain=float(g.mean()),lo=float(lo),hi=float(hi),status='exploratory')
    (out/'results.json').write_text(json.dumps(info,indent=2));print(info,flush=True)
    if not args.predict:return
    if not (all(s['gain']>0 for s in stat) and lo>0 and sum(s['wins'] for s in stat)>=8):
        print('Exploratory gate not passed. No candidate.');return
    q=pd.read_csv(root/'data/test.csv',usecols=lambda c:c!='n_messages')
    p94=pd.read_csv(args.p94_candidate);assert list(p94)==['id','discount'] and p94.id.equals(q.id)
    with np.load(root/'research/submission12/run1.npz',allow_pickle=False) as z:
        assert np.array_equal(z['id'],q.id.to_numpy(str));T4=z['T4'].copy()
        assert np.allclose(T4,.5*(z['S11']+z['T3']),rtol=0,atol=1e-10)
    C,p=crossfit(d,np.arange(len(d)),out/'cache','test')
    D,pv=make_features(d,q,np.arange(len(d)),np.arange(len(q)),out/'cache'/'test_query.npz')
    pred,_,_=final_predict(C,d.discount.to_numpy(),p,D,pv,T4,p94.discount.to_numpy(),q.km.isna().to_numpy())
    assert np.isfinite(pred).all() and np.all((pred>=0)&(pred<=100))
    sample=pd.read_csv(root/'data/sample_submission.csv');assert sample.id.equals(q.id)
    pd.DataFrame({'id':q.id,'discount':pred}).to_csv(out/'candidate_not_submitted.csv',index=False)
    print('Local candidate only. No Kaggle submission.')
if __name__=='__main__':main()
