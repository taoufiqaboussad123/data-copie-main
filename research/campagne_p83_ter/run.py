"""Confirmation P83-ter, paramètres gelés, sans écriture des archives historiques."""
import os, sys, subprocess, time, json, hashlib
from pathlib import Path
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
if __name__=='__main__' and '--supervise' in sys.argv:
    try:
        p=subprocess.run([sys.executable,'-B','-X','utf8',str(Path(__file__).resolve())],timeout=550)
        sys.exit(p.returncode)
    except subprocess.TimeoutExpired:
        (OUT/'status.json').write_text(json.dumps({'status':'timeout','limit_seconds':550}),encoding='utf8')
        sys.exit(2)
sys.path.insert(0,str(ROOT))
# Ce module limite l'affinité avant de charger les bibliothèques numériques.
from research.campagne_p83_bis import pilote as b
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.model_selection import KFold

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def local_geometry(tr,q):
    flex=tr.price_firm.eq(0).to_numpy(); qflex=q.price_firm.eq(0).to_numpy()
    candidates=[np.array([],dtype=int) for _ in range(len(q))]
    cities={}
    for city,ix in tr[flex].groupby('city').groups.items():
        ix=np.asarray(ix); cities[city]=ix
        qi=np.flatnonzero(q.city.eq(city).to_numpy()&qflex)
        xy=tr.loc[ix,['lat','lon']].to_numpy(float)
        qxy=q.loc[qi,['lat','lon']].to_numpy(float)
        valid=np.isfinite(xy).all(axis=1); ix=ix[valid]; xy=xy[valid]
        if not len(ix): continue
        validq=np.isfinite(qxy).all(axis=1); qi=qi[validq]; qxy=qxy[validq]
        tree=cKDTree(xy)
        for pos,near,point in zip(qi,tree.query_ball_point(qxy,.04),qxy):
            near=np.asarray(near,dtype=int)
            order=np.lexsort((ix[near],np.linalg.norm(xy[near]-point,axis=1)))
            candidates[pos]=ix[near[order]]
    return candidates,cities

def main():
    start=time.perf_counter(); b.p28.DEADLINE=start+530
    assert sha(ROOT/'data/train.csv')==b.SHA
    d=pd.read_csv(ROOT/'data/train.csv'); y=d.discount.to_numpy(float)
    assert len(d)==5000 and d.id.is_unique
    with np.load(ROOT/'research/campagne_p45/oof_aligned.npz',allow_pickle=False) as z:
        assert np.array_equal(z['id'],d.id.to_numpy(dtype=str))
        s11=z['adaptive'].copy(); folds=z['fold'].copy()
    out={k:np.full(len(d),np.nan) for k in ('T0','T1','T2','T3','T4','S11_T2')}
    controls=[]; fold_info=[]
    for fold,(it,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1):
        if time.perf_counter()>b.p28.DEADLINE: raise TimeoutError('Budget P83-ter')
        assert np.array_equal(iv,np.flatnonzero(folds==fold))
        tr=d.iloc[it].copy().reset_index(drop=True)
        q=d.iloc[iv].copy().reset_index(drop=True)
        rng=np.random.default_rng(830830)
        if fold==1:
            with np.load(ROOT/'research/campagne_p83_bis/pilot.npz',allow_pickle=False) as z:
                assert np.array_equal(z['idx'],iv) and np.array_equal(z['train_idx'],it)
                pit=z['pit_train'].copy()
                saved={k:z[k].copy() for k in out}
            with np.load(ROOT/'research/campagne_p28/fold_1.npz',allow_pickle=False) as z:
                assert np.array_equal(z['idx'],iv)
                ext={k:z['raw_'+k].copy() for k in ('p0','pm','q','lo','hi','amount')}
        else:
            pit=np.full(len(tr),np.nan)
            for j,(ia,ib) in enumerate(KFold(3,shuffle=True,random_state=830219).split(tr)):
                pred=b.p28.raw(tr.iloc[ia].copy(),tr.iloc[ib].copy(),3000+j)
                left,right=b.cdf_interval(pred,tr.discount.to_numpy(float)[ib])
                pit[ib]=left+rng.random(len(ib))*(right-left)
            ext=b.p28.raw(tr,q,fold)
        assert np.isfinite(pit).all()
        with np.load(ROOT/f'research/campagne_p22/fold_{fold}.npz',allow_pickle=False) as z:
            assert np.array_equal(z['idx'],iv)
            assert np.max(abs(ext['p0']-z['p0_shared']))<1e-9
            assert np.max(abs(ext['pm']-z['pm_shared']))<1e-9
            parity=float(np.max(abs(ext['amount']-z['shared'])))
            assert parity<1e-9
        flex=tr.price_firm.eq(0).to_numpy(); qflex=q.price_firm.eq(0).to_numpy()
        gu=pit[flex]; gl=float(np.median(gu)); ts=tr.seller_id.to_numpy(); qs=q.seller_id.to_numpy()
        candidates,cities=local_geometry(tr,q)
        def levels(mapping=None):
            lev=np.full(len(q),gl); counts=np.zeros(len(q),int)
            for i in np.flatnonzero(qflex):
                near=candidates[i]
                if mapping is not None: near=mapping[near]
                near=near[ts[near]!=qs[i]][:20]
                counts[i]=len(near)
                if len(near): lev[i]=b.median_weighted(gu,pit[near])
            return lev,counts
        local,counts=levels()
        t0=s11[iv].copy(); t1=ext['amount'].copy()
        t2=t0.copy(); t3=t0.copy()
        t2[qflex]=b.quantile(ext,gl)[qflex]
        t3[qflex]=b.quantile(ext,local)[qflex]
        pred=dict(T0=t0,T1=t1,T2=t2,T3=t3,T4=.5*t0+.5*t3,S11_T2=.5*t0+.5*t2)
        if fold==1:
            for k in pred: assert np.max(abs(pred[k]-saved[k]))<1e-9,(k,'parité pli 1')
        for k,v in pred.items(): out[k][iv]=v
        # Même contrôle de permutation des coordonnées que P83-bis.
        crng=np.random.default_rng(830840+fold); null=[]
        for _ in range(99):
            mapping=np.arange(len(tr))
            for ix in cities.values(): mapping[ix]=crng.permutation(ix)
            lev,_=levels(mapping)
            shuffled=t0.copy(); shuffled[qflex]=b.quantile(ext,lev)[qflex]
            null.append(float(np.mean(abs(y[iv]-t2)-abs(y[iv]-shuffled))))
        controls.append(null)
        info=dict(fold=fold,parity_max=parity,global_level=gl,
            coverage=int((qflex&(counts>0)).sum()),seconds=time.perf_counter()-start)
        fold_info.append(info)
        np.savez_compressed(OUT/f'fold_{fold}.npz',idx=iv,id=q.id.to_numpy(dtype=str),
            train_idx=it,pit_train=pit,local_level=local,neighbors=counts,
            control=np.asarray(null),**pred)
        print('Pli',fold,'terminé',round(info['seconds'],1),'s',flush=True)
    assert all(np.isfinite(v).all() for v in out.values())
    analyze(d,y,folds,out,np.asarray(controls),fold_info,start)

def analyze(d,y,fold,out,controls,info,start):
    loss={k:abs(y-v) for k,v in out.items()}
    contrasts=[('T0','T1'),('T0','T2'),('T0','T3'),('T0','T4'),
               ('T2','T3'),('S11_T2','T4'),('T3','T4')]
    codes,labels=pd.factorize(d.seller_id.astype(str)); ng=len(labels)
    cnt=np.bincount(codes,minlength=ng)
    sums=np.stack([np.bincount(codes,weights=loss[r]-loss[a],minlength=ng) for r,a in contrasts])
    rng=np.random.default_rng(830841); draws=[]
    for _ in range(100):
        ix=rng.integers(0,ng,size=(50,ng))
        draws.append((sums[:,ix].sum(axis=2)/cnt[ix].sum(axis=1)).T)
    draws=np.concatenate(draws); alpha=.05/(2*len(contrasts))
    comparisons={}
    for j,(r,a) in enumerate(contrasts):
        gain=loss[r]-loss[a]
        comparisons[r+'_'+a]=dict(gain=float(gain.mean()),
            fold_gain=[float(gain[fold==f].mean()) for f in range(1,6)],
            favorable_folds=int(sum(gain[fold==f].mean()>0 for f in range(1,6))),
            ci95_bonferroni=np.quantile(draws[:,j],[alpha,1-alpha]).tolist())
    flex=d.price_firm.eq(0).to_numpy(); missing=d.km.isna().to_numpy()
    masks=dict(tous=np.ones(len(d),bool),negociables=flex,fermes=~flex,
        anciens_negociables_sans_km=flex & d.reg_year.le(2011).to_numpy() & missing,
        km_absent=missing,km_present=~missing,dealer=d.seller_type.eq('dealer').to_numpy(),
        private=d.seller_type.eq('private').to_numpy())
    segments={k:dict(n=int(m.sum()),mae={a:float(v[m].mean()) for a,v in loss.items()})
              for k,m in masks.items() if m.any()}
    def diversity(mask):
        r=(y-out['T0'])[mask]; s=(y-out['T3'])[mask]
        return dict(n=int(mask.sum()),residual_correlation=float(np.corrcoef(r,s)[0,1]),
            opposite_sign_fraction=float(np.mean(r*s<0)),
            mean_abs_prediction_difference=float(np.mean(abs(out['T0'][mask]-out['T3'][mask]))))
    pooled=controls.mean(axis=0); observed=float((loss['T2']-loss['T3']).mean())
    result=dict(status='complete',seed=220319,cpu_affinity_limit=b.CPU,fold_info=info,
        mae={k:float(v.mean()) for k,v in loss.items()},
        fold_mae={k:[float(v[fold==f].mean()) for f in range(1,6)] for k,v in loss.items()},
        comparisons=comparisons,segments=segments,complementarity=dict(
            all=diversity(np.ones(len(d),bool)),negotiable=diversity(flex)),
        coordinate_control=dict(observed=observed,null_mean=float(pooled.mean()),
            null_interval=np.quantile(pooled,[.025,.975]).tolist(),
            p_upper=float((1+(pooled>=observed).sum())/100)),
        seconds=time.perf_counter()-start,manifest_sha256=sha(OUT/'MANIFESTE.md'),
        script_sha256=sha(Path(__file__)),pilot_script_sha256=sha(ROOT/'research/campagne_p83_bis/pilote.py'),
        train_sha256=sha(ROOT/'data/train.csv'))
    (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    (OUT/'status.json').write_text(json.dumps(dict(status='complete')),encoding='utf8')
    print(json.dumps(dict(mae=result['mae'],comparisons=comparisons,
          coordinate_control=result['coordinate_control'],seconds=result['seconds']),indent=2),flush=True)

if __name__=='__main__': main()
