"""P94: fit/evaluate only on official train and archived P83 artifacts.
Run: python p94_run.py --root REPO --output NEW_DIR [--predict] [--workers 4]
No submission to Kaggle. Outputs are exploratory.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,hashlib,json,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.model_selection import GroupKFold
from p93_run import arrays,take
from calibration import median,aux_matrix
import p92_advanced_spatial_hurdle as old
from features import build
from pit_transport import transport
from specialist import expert
from spatial_fields import field
from cdf_pool import build_cdfs,blends

def fit_once(train,query,y,p,pq,miss,G,F,Gq,Fq):
    X,S,E,L,V,t,s=train;A,B,Q,R,W,tv,sv=query
    F0,N,H=build_cdfs(X,S,E,L,V,t,s,y,p,A,B,Q,R,W,tv,sv,pq,G,F,Gq,Fq)
    _,a=aux_matrix(S,E,L,V,t,s);_,b=aux_matrix(B,Q,R,W,tv,sv)
    aux=old.calibrate(a,y,p,b,pq,ordinal=False)['distmix']
    p93=.75*median(F0)+.25*aux
    new=median(N);geo=median(H)
    ans={'P93':p93,'P93_CDF':median(F0),'P93_AUX':aux,'newpool':new,'geo_pool':geo,
         'point_uniform':.5*p93+.25*new+.25*geo,
         'point_missing':np.where(miss,.5*p93+.5*new,.5*p93+.25*new+.25*geo),
         'point_missing2':np.where(miss,.4*p93+.5*new+.1*geo,.55*p93+.2*new+.25*geo)}
    ans.update(blends(F0,N,H,aux,miss))
    ans['P94']=.5*ans['point_missing']+.5*ans['cdf_segment']
    return ans

def load(root,d,cache,seed,f):
    idx,p,X,S,E,L,V,t,s=arrays(root,d,seed,f,cache)
    path=cache/f'geo_{seed}_{f}.npz'
    with np.load(root/f'research/campagne_p83_quater_reprise/fold_{seed}_{f}.npz') as z:
        if path.exists():
            with np.load(path) as zz:
                assert np.array_equal(zz['idx'],idx);G=zz['G'];F=zz['F']
        else:
            G,F=field(d.iloc[z['train_idx']],d.iloc[idx],z['pit_train'])
            np.savez_compressed(path,idx=idx,G=G,F=F)
    return idx,p,(X,S,E,L,V,t,s),G,F

def cut(tup,i):
    X,S,E,L,V,t,s=tup
    return X[i],S[i],E[i],L[i],V[i],take(t,i),take(s,i)

def evaluate(job):
    root,cache,seed,f=job
    d=pd.read_csv(root/'data/train.csv',usecols=lambda c:c!='n_messages')
    idx,p,mat,G,F=load(root,d,cache,seed,f)
    y=d.discount.to_numpy()[idx];g=d.seller_id.to_numpy()[idx];miss=d.km.isna().to_numpy()[idx]
    pred={'T4':p.copy()};seen=np.zeros(len(idx),int)
    for a,b in GroupKFold(5).split(p,groups=g):
        assert not set(g[a])&set(g[b]);seen[b]+=1
        vals=fit_once(cut(mat,a),cut(mat,b),y[a],p[a],p[b],miss[b],G[a],F[a],G[b],F[b])
        for k,v in vals.items():pred.setdefault(k,np.full(len(idx),np.nan))[b]=v
    assert (seen==1).all() and all(np.isfinite(v).all() for v in pred.values())
    print(seed,f,flush=True)
    return seed,f,pd.DataFrame(dict(idx=idx,id=d.id.iloc[idx].to_numpy(),fold=f,y=y,**pred))

def test_predict(job):
    root,cache,seed,f,query,pq,miss,Gq,Fq,choice=job
    d=pd.read_csv(root/'data/train.csv',usecols=lambda c:c!='n_messages')
    idx,p,mat,G,F=load(root,d,cache,seed,f)
    r=fit_once(mat,query,d.discount.to_numpy()[idx],p,pq,miss,G,F,Gq,Fq)
    print('test fitted',seed,f,flush=True)
    return r[choice]

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--cache',type=Path,default=None,help='Optional trusted cache produced by this exact code on official data')
    ap.add_argument('--workers',type=int,default=4);ap.add_argument('--predict',action='store_true')
    args=ap.parse_args();root=args.root.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    cache=args.cache.resolve() if args.cache else out/'cache';cache.mkdir(parents=True,exist_ok=True)
    assert hashlib.sha256((root/'data/train.csv').read_bytes()).hexdigest()==old.SHA
    d=pd.read_csv(root/'data/train.csv',usecols=lambda c:c!='n_messages');assert len(d)==5000 and d.id.is_unique
    jobs=[(root,cache,s,f) for s in old.SEEDS for f in range(1,6)]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:res=list(ex.map(evaluate,jobs))
    rr=[];ff=[];oofs=[]
    for seed in old.SEEDS:
        a=pd.concat([df for s,f,df in res if s==seed]).sort_values('idx')
        assert np.array_equal(a.idx,np.arange(len(d))) and np.array_equal(a.id,d.id)
        a.to_csv(out/f'oof_{seed}.csv',index=False);oofs.append(a)
        for k in a.columns[4:]:
            g=np.abs(a.y-a.P93)-np.abs(a.y-a[k]);lo,hi=old.bootstrap(g.to_numpy(),d.seller_id.to_numpy())
            rr.append(dict(seed=seed,model=k,mae=np.abs(a.y-a[k]).mean(),gain=float(g.mean()),lo=lo,hi=hi,wins=int((g.groupby(a.fold).mean()>0).sum())))
            for f in range(1,6):ff.append(dict(seed=seed,fold=f,model=k,mae=np.abs(a.loc[a.fold==f,'y']-a.loc[a.fold==f,k]).mean()))
    pd.DataFrame(rr).to_csv(out/'results.csv',index=False);pd.DataFrame(ff).to_csv(out/'fold_results.csv',index=False)
    choice=CHOICE
    gs=np.mean([np.abs(a.y-a.P93)-np.abs(a.y-a[choice]) for a in oofs],axis=0)
    lo,hi=old.bootstrap(gs,d.seller_id.to_numpy())
    report=dict(choice=choice,gain=float(gs.mean()),lo=float(lo),hi=float(hi),status='exploratory')
    (out/'summary.json').write_text(json.dumps(report,indent=2));print(report)
    if not args.predict:return
    checks=pd.DataFrame(rr).query("model==@choice")
    if not ((checks.gain>0).all() and lo>0 and checks.wins.sum()>=7):
        print('No candidate: exploratory gate did not pass.');return
    q=pd.read_csv(root/'data/test.csv',usecols=lambda c:c!='n_messages')
    with np.load(root/'research/submission12/run1.npz') as z:
        assert np.array_equal(q.id.to_numpy(str),z['id']);p=z['T4'];assert np.allclose(p,.5*(z['T3']+z['S11']),rtol=0,atol=1e-10)
        query=(*build(d,q,p,z['T3'],z['S11'],z['local_level'],z['pit_train']),transport(d,q,p,z['T3'],z['S11'],z['local_level'],z['pit_train']),expert(d,q))
        G,F=field(d,q,z['pit_train'])
    jj=[(root,cache,s,f,query,p,q.km.isna().to_numpy(),G,F,choice) for _,_,s,f in jobs]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:pr=list(ex.map(test_predict,jj))
    ans=np.clip(np.mean(pr,axis=0),0,100);assert len(ans)==len(q) and np.isfinite(ans).all()
    sample=pd.read_csv(root/'data/sample_submission.csv');assert sample.id.equals(q.id) and list(sample)==['id','discount']
    pd.DataFrame({'id':q.id,'discount':ans}).to_csv(out/'candidate_not_submitted.csv',index=False)
    print('Local CSV generated. No Kaggle submission.')
CHOICE='P94'
if __name__=='__main__':main()
