"""P93: pooled conditional CDF + auxiliary shape / direct expert calibration.
No Kaggle submission. Default compares on the original 10 P83 outer folds.
Usage: python p93_run.py --root REPO --output NEW_DIRECTORY [--predict]
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np,pandas as pd,sklearn
from sklearn.model_selection import GroupKFold
import p92_advanced_spatial_hurdle as old
from features import build
from pit_transport import transport
from specialist import expert
from calibration import predict

def arrays(root,d,seed,f,cache):
    path=root/'research/campagne_p83_quater_reprise'/f'fold_{seed}_{f}.npz'
    with np.load(path,allow_pickle=False) as z:
        it,iv=z['train_idx'],z['idx']
        assert len(it)==4000 and len(iv)==1000 and not np.intersect1d(it,iv).size
        assert len(np.unique(np.r_[it,iv]))==len(d)
        assert np.array_equal(d.id.iloc[iv].to_numpy(str),z['id'])
        p=z['T4'].copy();t3=z['T3'];s11=z['S11'];local=z['local_level'];pit=z['pit_train']
        assert np.allclose(p,.5*t3+.5*s11,rtol=0,atol=1e-10)
        fpath=cache/f'feature_{seed}_{f}.npz'
        tpath=cache/f'transport_{seed}_{f}.npz'
        spath=cache/f'specialist_{seed}_{f}.npz'
        if fpath.exists():
            with np.load(fpath,allow_pickle=False) as r:
                assert np.array_equal(r['idx'],iv) and np.array_equal(r['id'],z['id'])
                assert np.array_equal(r['p'],p)
                X,S,E,L,V=(r[k].copy() for k in ['X','S','E','L','V'])
        else:
            X,S,E,L,V=build(d.iloc[it],d.iloc[iv],p,t3,s11,local,pit)
            np.savez_compressed(fpath,X=X,S=S,E=E,L=L,V=V,p=p,idx=iv,id=z['id'])
        if tpath.exists():
            with np.load(tpath,allow_pickle=False) as r:
                assert np.array_equal(r['idx'],iv)
                t={k:r[k].copy() for k in r.files if k!='idx'}
        else:
            t=transport(d.iloc[it],d.iloc[iv],p,t3,s11,local,pit)
            np.savez_compressed(tpath,idx=iv,**t)
        if spath.exists():
            with np.load(spath,allow_pickle=False) as r:
                assert np.array_equal(r['idx'],iv)
                s={k:r[k].copy() for k in r.files if k!='idx'}
        else:
            s=expert(d.iloc[it],d.iloc[iv])
            np.savez_compressed(spath,idx=iv,**s)
    return iv,p,X,S,E,L,V,t,s

def take(x,ix): return {k:v[ix] for k,v in x.items()}
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--predict',action='store_true')
    # Only reuse cache created by this exact implementation on official train.
    parser.add_argument('--cache',type=Path,default=None)
    args=parser.parse_args()
    root=args.root.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    cache=out/'cache' if args.cache is None else args.cache.resolve()
    cache.mkdir(parents=True,exist_ok=True)
    t0=time.time()
    trainpath=root/'data/train.csv'
    assert hashlib.sha256(trainpath.read_bytes()).hexdigest()==old.SHA
    d=pd.read_csv(trainpath,usecols=lambda c:c!='n_messages')
    assert len(d)==5000 and d.id.is_unique
    allrows=[];saved=[];allgains=[];foldrows=[]
    for seed in old.SEEDS:
        pieces=[];seen=np.zeros(len(d),int)
        for f in range(1,6):
            idx,p,X,S,E,L,V,t,s=arrays(root,d,seed,f,cache)
            y=d.discount.to_numpy(float)[idx];g=d.seller_id.to_numpy()[idx]
            seen[idx]+=1;pred={'T4':p.copy()}
            coverage=np.zeros(len(idx),int)
            for a,b in GroupKFold(5).split(p,groups=g):
                assert not set(g[a])&set(g[b])
                coverage[b]+=1
                r=predict(X[a],S[a],E[a],L[a],V[a],take(t,a),take(s,a),y[a],p[a],
                          X[b],S[b],E[b],L[b],V[b],take(t,b),take(s,b),p[b])
                r['P92']=old.calibrate(X[a],y[a],p[a],X[b],p[b],ordinal=False)['distmix']
                for k,v in r.items():pred.setdefault(k,np.full(len(idx),np.nan))[b]=v
            assert (coverage==1).all()
            assert all(np.isfinite(v).all() for v in pred.values())
            frame=pd.DataFrame(dict(idx=idx,id=d.id.iloc[idx].to_numpy(),fold=f,y=y,**pred))
            pieces.append(frame);saved.append((X,S,E,L,V,t,s,y,p))
            for k,v in pred.items():
                foldrows.append(dict(seed=seed,fold=f,model=k,mae=np.abs(y-v).mean(),
                    gain_vs_P92=(np.abs(y-pred['P92'])-np.abs(y-v)).mean()))
            print(seed,f,'P92',round(np.abs(y-pred['P92']).mean(),6),'P93',round(np.abs(y-pred['P93']).mean(),6),flush=True)
        assert (seen==1).all()
        df=pd.concat(pieces).sort_values('idx')
        assert np.array_equal(df.id,d.id)
        df.to_csv(out/f'oof_{seed}.csv',index=False)
        loss=np.abs(df.y-df.P92).to_numpy()
        for k in ['T4','P92','P93_CDF','P93_AUX','P93']:
            gains=loss-np.abs(df.y-df[k]).to_numpy()
            lo,hi=old.bootstrap(gains,d.seller_id.to_numpy())
            allrows.append(dict(seed=seed,model=k,mae=np.abs(df.y-df[k]).mean(),gain_vs_P92=gains.mean(),
                lo=lo,hi=hi,wins=sum(gains[df.fold==f].mean()>0 for f in range(1,6))))
            if k=='P93':allgains.append(gains)
        pd.DataFrame(allrows).to_csv(out/'results.csv',index=False)
        pd.DataFrame(foldrows).to_csv(out/'fold_results.csv',index=False)
    mean_gain=np.mean(allgains,axis=0)
    lo,hi=old.bootstrap(mean_gain,d.seller_id.to_numpy())
    tab=pd.DataFrame(allrows);print(tab.to_string(index=False),flush=True)
    pd.DataFrame([dict(gain_vs_P92=mean_gain.mean(),lo=lo,hi=hi)]).to_csv(out/'pooled_same_rows.csv',index=False)
    (out/'run_info.json').write_text(json.dumps(dict(status='exploratory',numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,seconds=time.time()-t0),indent=2))
    if not args.predict:return
    gate=tab[tab.model=='P93']
    if not ((gate.gain_vs_P92>=.025)&(gate.lo>0)&(gate.wins>=4)).all():
        print('Local gate not passed; no candidate generated.');return
    q=pd.read_csv(root/'data/test.csv',usecols=lambda c:c!='n_messages')
    with np.load(root/'research/submission12/run1.npz',allow_pickle=False) as z:
        assert np.array_equal(q.id.to_numpy(str),z['id'])
        p=z['T4'];t3=z['T3'];s11=z['S11'];local=z['local_level'];pit=z['pit_train']
        assert np.allclose(p,.5*(t3+s11),rtol=0,atol=1e-10)
        A,B,Q,R,W=build(d,q,p,t3,s11,local,pit)
        tv=transport(d,q,p,t3,s11,local,pit);sv=expert(d,q)
    cand=[]
    for X,S,E,L,V,t,s,y,pt in saved:
        r=predict(X,S,E,L,V,t,s,y,pt,A,B,Q,R,W,tv,sv,p)
        cand.append(r['P93'])
    ans=np.clip(np.mean(cand,axis=0),0,100)
    assert len(ans)==len(q) and np.isfinite(ans).all()
    sample=pd.read_csv(root/'data/sample_submission.csv')
    assert list(sample)==['id','discount'] and sample.id.equals(q.id)
    pd.DataFrame({'id':q.id,'discount':ans}).to_csv(out/'candidate_not_submitted.csv',index=False)
    print('Candidate generated. No Kaggle submission.')
if __name__=='__main__':main()
