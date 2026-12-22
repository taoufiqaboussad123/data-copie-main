"""P96-X: true T4 nested pilot for the HISTORICAL project/environment.

This entry point cannot be executed in the current lightweight sklearn runtime;
it is supplied for Codex in the original project environment. It verifies
strict historical numeric parity before attempting nested training.
No writes to P83/P94 archives, no Kaggle submission.
"""
import argparse,hashlib,json,time,sys
from pathlib import Path

SHA='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
SEEDS=(84471613,84471614)
TOL=1e-8

def historical_import(root):
    # Import in the order used by P83-quater's worker.
    sys.path.insert(0,str(root))
    from research.campagne_p83_bis import pilote as b
    from research.campagne_p83_ter.run import local_geometry
    from research.submission8.prepare import predict as s8_predict
    return b,local_geometry,s8_predict

def adaptive(tr,q,base):
    result=base.copy()
    for city,pos in q.groupby('city').indices.items():
        ref=tr[tr.city.eq(city)&tr.price_firm.eq(0)]
        if ref.empty:continue
        v=q.iloc[pos]
        dist=np.hypot(v.lat.to_numpy()[:,None]-ref.lat.to_numpy(),v.lon.to_numpy()[:,None]-ref.lon.to_numpy())
        allowed=(dist<.04)&(v.seller_id.to_numpy()[:,None]!=ref.seller_id.to_numpy())
        order=np.argsort(dist,axis=1,kind='stable')
        ranked=np.take_along_axis(allowed,order,axis=1);ranked&=np.cumsum(ranked,axis=1)<=20
        mask=np.zeros_like(allowed);np.put_along_axis(mask,order,ranked,axis=1)
        n=mask.sum(1);values=ref.discount.to_numpy(float)
        mean=np.divide(mask@values,n,out=np.full(len(v),values.mean()),where=n>0)
        use=v.price_firm.eq(0).to_numpy()&(n>0)
        delta=.5*n/(n+5)*(mean-values.mean());result[pos[use]]=np.clip(base[pos[use]]+delta[use],0,100)
    return result

def historical_t4(tr,query,fold,mods):
    """P83-quater worker expressed as pure train/query computation, with original seed schedule."""
    b,local_geometry,s8_predict=mods
    b.p28.DEADLINE=float('inf')
    tr=tr.copy().reset_index(drop=True);q=query.copy().reset_index(drop=True);q['discount']=np.nan
    assert not set(tr.id)&set(q.id)
    with threadpool_limits(limits=1):
        branches=[s8_predict(tr,q,fold,m) for m in ('A','historical','diversified')]
        s8=(branches[0]+(branches[1]+branches[2])/2)/2
    ext=b.p28.raw(tr,q,fold)
    s11=adaptive(tr,q,.75*s8+.25*ext['amount'])
    pit=np.full(len(tr),np.nan);rng=np.random.default_rng(830830)
    # Preserve the original P83 inner PIT recipe exactly (including KFold convention).
    for j,(ia,ib) in enumerate(KFold(3,shuffle=True,random_state=830219).split(tr)):
        assert not np.intersect1d(ia,ib).size
        pp=b.p28.raw(tr.iloc[ia].copy(),tr.iloc[ib].copy(),3000+j)
        left,right=b.cdf_interval(pp,tr.discount.to_numpy(float)[ib])
        pit[ib]=left+rng.random(len(ib))*(right-left)
    assert np.isfinite(pit).all()
    flex=tr.price_firm.eq(0).to_numpy();qflex=q.price_firm.eq(0).to_numpy()
    gu=pit[flex];local=np.full(len(q),float(np.median(gu)))
    ts=tr.seller_id.to_numpy();qs=q.seller_id.to_numpy()
    candidates,_=local_geometry(tr,q)
    counts=np.zeros(len(q),int)
    for i in np.flatnonzero(qflex):
        near=candidates[i];near=near[ts[near]!=qs[i]][:20];counts[i]=len(near)
        if len(near):local[i]=b.median_weighted(gu,pit[near])
    t3=s11.copy();t3[qflex]=b.quantile(ext,local)[qflex];T4=.5*s11+.5*t3
    assert np.isfinite(T4).all()
    return dict(S11=s11,T3=t3,T4=T4,local_level=local,neighbors=counts,pit_train=pit)

def parity(d,it,iv,fold,z,mods,out):
    assert np.array_equal(d.id.iloc[iv].to_numpy(str),z['id'])
    actual=historical_t4(d.iloc[it],d.iloc[iv],fold,mods)
    err={k:float(np.max(np.abs(actual[k]-z[k]))) for k in actual}
    (out/'parity.json').write_text(json.dumps(dict(tolerance=TOL,errors=err,status='pass' if max(err.values())<=TOL else 'fail'),indent=2))
    print('Strict historical parity:',err,flush=True)
    if not all(np.isfinite(v) and v<=TOL for v in err.values()):
        raise RuntimeError('Exact T4 parity failed. Stop; do not train P96-X and do not claim reproduction.')
    return actual

def feature_set(tr,q,z,p94dir):
    # P94 package imports are delayed until the historical baseline has passed parity.
    sys.path.insert(0,str(p94dir))
    from features import build
    from pit_transport import transport
    from specialist import expert
    from spatial_fields import field
    tr=tr.copy().reset_index(drop=True);q=q.copy().reset_index(drop=True);q['discount']=np.nan
    p=z['T4'];t=z['T3'];s=z['S11'];local=z['local_level'];pit=z['pit_train']
    matrix=(*build(tr,q,p,t,s,local,pit),transport(tr,q,p,t,s,local,pit),expert(tr,q))
    G,F=field(tr,q,pit)
    return matrix,G,F

def combine(pieces,order):
    arr=[]
    for j in range(5):arr.append(np.concatenate([m[0][j] for m in pieces],axis=0)[order])
    for j in [5,6]:
        keys=pieces[0][0][j].keys();arr.append({k:np.concatenate([m[0][j][k] for m in pieces],axis=0)[order] for k in keys})
    G=np.concatenate([m[1] for m in pieces],axis=0)[order];F=np.concatenate([m[2] for m in pieces],axis=0)[order]
    return tuple(arr),G,F

def main():
    global np,pd,KFold,GroupKFold,threadpool_limits
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,required=True);ap.add_argument('--p94-dir',type=Path,required=True)
    ap.add_argument('--p95-dir',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--seed',type=int,choices=SEEDS,default=84471613);ap.add_argument('--fold',type=int,choices=range(1,6),default=1)
    ap.add_argument('--parity-only',action='store_true')
    args=ap.parse_args();root=args.root.resolve();p94dir=args.p94_dir.resolve();p95dir=args.p95_dir.resolve();out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    # Match historical import order before reading numeric data.
    mods=historical_import(root)
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import KFold,GroupKFold
    from threadpoolctl import threadpool_limits
    path=root/'data/train.csv';assert hashlib.sha256(path.read_bytes()).hexdigest()==SHA
    d=pd.read_csv(path,usecols=lambda c:c!='n_messages');assert len(d)==5000 and d.id.is_unique
    z=np.load(root/f'research/campagne_p83_quater_reprise/fold_{args.seed}_{args.fold}.npz',allow_pickle=False)
    it,iv=z['train_idx'],z['idx'];assert not np.intersect1d(it,iv).size and len(it)==4000 and len(iv)==1000
    # Historical dependencies may fail to import; do not silently substitute any library.
    parity(d,it,iv,args.fold,z,mods,out)
    if args.parity_only:return
    # Reference predictions T4 are generated inside four group-disjoint splits of only outer train.
    parts=[];ids=[];pp=[]
    for j,(a,b) in enumerate(GroupKFold(4).split(it,groups=d.seller_id.iloc[it])):
        ia,ib=it[a],it[b];assert not set(d.seller_id.iloc[ia])&set(d.seller_id.iloc[ib])
        base=historical_t4(d.iloc[ia],d.iloc[ib],args.fold,mods)
        np.savez_compressed(out/f'inner_{j}_base.npz',train_idx=ia,idx=ib,id=d.id.iloc[ib].to_numpy(str),**base)
        parts.append(feature_set(d.iloc[ia],d.iloc[ib],base,p94dir));ids.append(ib);pp.append(base['T4'])
        print('True T4 inner fold completed',j,flush=True)
    ii=np.concatenate(ids);order=np.argsort(ii);assert np.array_equal(ii[order],np.sort(it))
    p=np.concatenate(pp)[order];mat,G,F=combine(parts,order)
    q=d.iloc[iv];query,Gq,Fq=feature_set(d.iloc[it],q,z,p94dir)
    # API from the original P94 package; train with the new 4000 honest inner T4 feature rows.
    from p94_run import fit_once,cut
    y=d.discount.iloc[np.sort(it)].to_numpy();yv=q.discount.to_numpy();pq=z['T4'];missing=q.km.isna().to_numpy()
    ref=pd.read_csv(p95dir/f'oof_{args.seed}.csv').set_index('idx').loc[iv]
    assert np.array_equal(ref.id.to_numpy(),q.id.to_numpy()) and np.array_equal(ref.y.to_numpy(),yv)
    baseline=pd.DataFrame(dict(idx=iv,id=q.id.to_numpy(),y=yv,T4=pq,P94=ref.P94.to_numpy(),P95=ref.P95.to_numpy()))
    # Fixed 800-row group-wise control; no outer labels to choose groups or fit.
    gg=d.seller_id.iloc[np.sort(it)].to_numpy();unique=np.random.default_rng(9600+args.fold).permutation(np.unique(gg))
    cum=np.cumsum([np.sum(gg==g) for g in unique]);sel=np.flatnonzero(np.isin(gg,unique[:np.searchsorted(cum,800)+1]))
    for name,ix in [('cal800',sel),('cal4000',np.arange(len(y)))]:
        r=fit_once(cut(mat,ix),query,y[ix],p[ix],pq,missing,G[ix],F[ix],Gq,Fq)
        for k,v in r.items():
            assert np.isfinite(v).all();baseline[f'{name}_{k}']=v
    baseline['blend_P95_cal4000']=.5*(baseline.P95+baseline.cal4000_P94)
    baseline.to_csv(out/'pilot_oof.csv',index=False)
    scores={k:float(np.abs(baseline[k]-yv).mean()) for k in baseline if k not in ['idx','id','y']}
    (out/'scores.json').write_text(json.dumps(scores,indent=2))
    print(scores,flush=True)
    print('Single outer pilot only. No submission.')
if __name__=='__main__':main()
