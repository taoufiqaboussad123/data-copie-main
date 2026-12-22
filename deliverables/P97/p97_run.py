"""Validate and replay selected P97 route using P95/P96 caches. No Kaggle submission."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
from p97_model import route_fixed
from p92_advanced_spatial_hurdle import bootstrap,SHA,SEEDS

def read_cache(cache,s,f,it,iv):
    A=[np.load(cache/f'p95_work/features_{s}_{f}_{k}.npz',allow_pickle=False) for k in range(5)]
    B=[np.load(cache/f'p96_work/market_{s}_{f}_{k}.npz',allow_pickle=False) for k in range(5)]
    for a,b in zip(A,B):
        for key in ('it','iv'):assert np.array_equal(a[key],b[key])
    ii=np.concatenate([a['iv'] for a in A[:4]]);order=np.argsort(ii)
    assert np.array_equal(ii[order],np.sort(it)) and np.array_equal(A[4]['iv'],iv)
    C,p=[np.concatenate([a[k] for a in A[:4]])[order] for k in ('C','p')]
    M=np.concatenate([b['M'] for b in B[:4]])[order]
    return C,p,A[4]['C'],A[4]['p'],M,B[4]['M']

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,required=True,help='original repo with data/ and research/ archives')
    ap.add_argument('--cache-root',type=Path,required=True,help='root extracted from P92-P96 archive, with p95_work and p96_work')
    ap.add_argument('--p96-dir',type=Path,required=True)
    ap.add_argument('--p96-candidate',type=Path)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--predict',action='store_true')
    args=ap.parse_args();root=args.root;cache=args.cache_root;out=args.output
    if args.predict and not args.p96_candidate:ap.error('--predict requires --p96-candidate')
    assert hashlib.sha256((root/'data/train.csv').read_bytes()).hexdigest()==SHA
    d=pd.read_csv(root/'data/train.csv',usecols=lambda c:c!='n_messages')
    out.mkdir(parents=True,exist_ok=False);scores=[];gs=[]
    for s in SEEDS:
        ref=pd.read_csv(args.p96_dir/f'oof_{s}.csv').set_index('idx');rr=[]
        for f in range(1,6):
            with np.load(root/f'research/campagne_p83_quater_reprise/fold_{s}_{f}.npz',allow_pickle=False) as z:
                it,iv,T4=z['train_idx'].copy(),z['idx'].copy(),z['T4'].copy()
                assert np.array_equal(z['id'],d.id.iloc[iv].to_numpy(str))
            C,p,D,pv,M,Mq=read_cache(cache,s,f,it,iv)
            tr=d.iloc[np.sort(it)];q=d.iloc[iv];a=ref.loc[iv]
            assert np.array_equal(a.id,q.id) and np.array_equal(a.y,q.discount) and np.allclose(a.T4,T4,atol=1e-10,rtol=0)
            pred,spatial=route_fixed(tr,q,C,tr.discount.to_numpy(),p,D,pv,T4,a.P96.to_numpy(),M,Mq)
            rr.append(pd.DataFrame(dict(idx=iv,id=q.id.to_numpy(),fold=f,y=q.discount.to_numpy(),T4=T4,P96=a.P96.to_numpy(),geo_expert=spatial,P97=pred)))
        a=pd.concat(rr).sort_values('idx');assert np.array_equal(a.idx,np.arange(len(d))) and np.array_equal(a.id,d.id)
        a.to_csv(out/f'oof_{s}.csv',index=False)
        g=(abs(a.y-a.P96)-abs(a.y-a.P97)).to_numpy();gs.append(g);lo,hi=bootstrap(g,d.seller_id)
        scores.append(dict(seed=int(s),P96=float(abs(a.y-a.P96).mean()),P97=float(abs(a.y-a.P97).mean()),gain=float(g.mean()),lo=float(lo),hi=float(hi),wins=int((pd.Series(g).groupby(a.fold.to_numpy()).mean()>0).sum())))
    g=np.mean(gs,axis=0);lo,hi=bootstrap(g,d.seller_id)
    info=dict(seeds=scores,mean_gain=float(g.mean()),lo=float(lo),hi=float(hi),status='exploratory')
    (out/'results.json').write_text(json.dumps(info,indent=2));print(info)
    if not args.predict:return
    if not all(i['gain']>0 for i in scores) or lo<=0 or sum(i['wins'] for i in scores)<8:
        print('Exploratory gate not passed; no candidate.');return
    q=pd.read_csv(root/'data/test.csv',usecols=lambda c:c!='n_messages')
    A=[np.load(cache/f'p95_work/testfeatures_{k}.npz') for k in range(5)]
    B=[np.load(cache/f'p96_work/test_market_{k}.npz') for k in range(5)]
    for a,b in zip(A,B):
        for k in ('it','iv','id'):assert np.array_equal(a[k],b[k])
    ii=np.concatenate([a['iv'] for a in A[:4]]);order=np.argsort(ii);assert np.array_equal(ii[order],np.arange(len(d)))
    assert np.array_equal(A[4]['id'],q.id.to_numpy(str))
    C,p=[np.concatenate([a[k] for a in A[:4]])[order] for k in ('C','p')]
    M=np.concatenate([b['M'] for b in B[:4]])[order]
    with np.load(root/'research/submission12/run1.npz',allow_pickle=False) as z:
        assert np.array_equal(z['id'],q.id.to_numpy(str));T4=z['T4'].copy()
    p96=pd.read_csv(args.p96_candidate);assert list(p96)==['id','discount'] and p96.id.equals(q.id)
    assert q.id.equals(pd.read_csv(root/'data/sample_submission.csv').id)
    pred,_=route_fixed(d,q,C,d.discount.to_numpy(),p,A[4]['C'],A[4]['p'],T4,p96.discount.to_numpy(),M,B[4]['M'])
    assert np.isfinite(pred).all() and np.all((pred>=0)&(pred<=100))
    pd.DataFrame(dict(id=q.id,discount=pred)).to_csv(out/'candidate_not_submitted.csv',index=False)
    print('Local prediction only, no Kaggle submission.')
if __name__=='__main__':main()
