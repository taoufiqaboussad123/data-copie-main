"""P83-quater, superviseur borné et travailleurs isolés par pli."""
import os,sys,time,json,hashlib,subprocess
from pathlib import Path
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
SEEDS=(84471613,84471614)

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write_json(name,obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf8')

def supervise():
    jobs=[(s,f) for f in range(1,6) for s in SEEDS]
    if list(OUT.glob('fold_*.npz')): raise RuntimeError('Archives présentes, aucun écrasement autorisé')
    active={}; start=time.perf_counter()
    def stop():
        for proc,log in active.values():
            if proc.poll() is None: proc.terminate()
            proc.wait(); log.close()
    try:
        while jobs or active:
            if time.perf_counter()-start>850:
                stop(); write_json('status.json',dict(status='timeout',seconds=time.perf_counter()-start)); return 2
            for job,(proc,log) in list(active.items()):
                code=proc.poll()
                if code is None: continue
                log.close(); del active[job]
                if code:
                    stop(); write_json('status.json',dict(status='worker_failed',job=job,code=code)); return 1
                print('Terminé',job,round(time.perf_counter()-start,1),'s',flush=True)
            while jobs and len(active)<2:
                s,f=jobs.pop(0); log=(OUT/f'worker_{s}_{f}.log').open('w',encoding='utf8')
                proc=subprocess.Popen([sys.executable,'-B','-X','utf8',str(Path(__file__).resolve()),
                                       '--worker',str(s),str(f)],stdout=log,stderr=subprocess.STDOUT)
                active[(s,f)]=(proc,log)
            time.sleep(.5)
        elapsed=time.perf_counter()-start
        remaining=max(1,890-elapsed)
        p=subprocess.run([sys.executable,'-B','-X','utf8',str(Path(__file__).resolve()),'--analyze'],
                         timeout=remaining)
        if p.returncode: return p.returncode
        write_json('status.json',dict(status='complete',seconds=time.perf_counter()-start))
        return 0
    finally:
        if active: stop()

if __name__=='__main__' and '--supervise' in sys.argv:
    sys.exit(supervise())

def assist(only_four=False):
    # Les verrous empêchent tout double entraînement avec le superviseur initial.
    start=time.perf_counter(); active={}; jobs=[(s,f) for f in ((4,) if only_four else (5,4)) for s in SEEDS]
    while jobs or active:
        if time.perf_counter()-start>(240 if only_four else 450):
            for proc,log in active.values():
                if proc.poll() is None: proc.terminate()
                proc.wait(); log.close()
            return 2
        for job,(proc,log) in list(active.items()):
            if proc.poll() is not None:
                log.close(); del active[job]
                if proc.returncode: return proc.returncode
        while jobs and len(active)<2:
            s,f=jobs.pop(0); log=(OUT/f'assist_{s}_{f}.log').open('w',encoding='utf8')
            proc=subprocess.Popen([sys.executable,'-B','-X','utf8',str(Path(__file__).resolve()),
                '--worker',str(s),str(f)],stdout=log,stderr=subprocess.STDOUT)
            active[(s,f)]=(proc,log)
        time.sleep(.5)
    return 0

if __name__=='__main__' and '--assist' in sys.argv:
    sys.exit(assist())
if __name__=='__main__' and '--assist4' in sys.argv:
    sys.exit(assist(True))

sys.path.insert(0,str(ROOT))
# Le module limite chaque processus à la même moitié de l'affinité disponible.
from research.campagne_p83_bis import pilote as b
from research.campagne_p83_ter.run import local_geometry
from research.submission8.prepare import predict as s8_predict
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

def load():
    path=ROOT/'data/train.csv'; assert sha(path)==b.SHA
    d=pd.read_csv(path,usecols=lambda c:c!='n_messages')
    assert len(d)==5000 and d.id.is_unique
    return d

def adaptive(tr,q,base):
    result=base.copy()
    for city,pos in q.groupby('city').indices.items():
        ref=tr[tr.city.eq(city)&tr.price_firm.eq(0)]
        if ref.empty: continue
        v=q.iloc[pos]
        dist=np.hypot(v.lat.to_numpy()[:,None]-ref.lat.to_numpy(),
                      v.lon.to_numpy()[:,None]-ref.lon.to_numpy())
        allowed=(dist<.04)&(v.seller_id.to_numpy()[:,None]!=ref.seller_id.to_numpy())
        order=np.argsort(dist,axis=1,kind='stable')
        ranked=np.take_along_axis(allowed,order,axis=1)
        ranked &= np.cumsum(ranked,axis=1)<=20
        mask=np.zeros_like(allowed); np.put_along_axis(mask,order,ranked,axis=1)
        n=mask.sum(axis=1); vals=ref.discount.to_numpy(float)
        mean=np.divide(mask@vals,n,out=np.full(len(v),vals.mean()),where=n>0)
        use=v.price_firm.eq(0).to_numpy()&(n>0)
        delta=.5*n/(n+5)*(mean-vals.mean())
        result[pos[use]]=np.clip(base[pos[use]]+delta[use],0,100)
    return result

def worker(seed,fold):
    assert seed in SEEDS and 1<=fold<=5
    out=OUT/f'fold_{seed}_{fold}.npz'
    if out.exists(): raise FileExistsError(out)
    start=time.perf_counter(); b.p28.DEADLINE=start+830
    d=load(); it,iv=list(KFold(5,shuffle=True,random_state=seed).split(d))[fold-1]
    assert not np.intersect1d(it,iv).size
    tr=d.iloc[it].copy().reset_index(drop=True); q=d.iloc[iv].copy().reset_index(drop=True)
    q['discount']=np.nan
    with threadpool_limits(limits=1):
        branches=[s8_predict(tr,q,fold,m) for m in ('A','historical','diversified')]
        s8=(branches[0]+(branches[1]+branches[2])/2)/2
    ext=b.p28.raw(tr,q,fold)
    s11=adaptive(tr,q,.75*s8+.25*ext['amount'])
    print('S11',round(time.perf_counter()-start,1),flush=True)
    pit=np.full(len(tr),np.nan); rng=np.random.default_rng(830830)
    for j,(ia,ib) in enumerate(KFold(3,shuffle=True,random_state=830219).split(tr)):
        assert not np.intersect1d(ia,ib).size
        pred=b.p28.raw(tr.iloc[ia].copy(),tr.iloc[ib].copy(),3000+j)
        left,right=b.cdf_interval(pred,tr.discount.to_numpy(float)[ib])
        pit[ib]=left+rng.random(len(ib))*(right-left)
    assert np.isfinite(pit).all()
    flex=tr.price_firm.eq(0).to_numpy(); qflex=q.price_firm.eq(0).to_numpy()
    gu=pit[flex]; gl=float(np.median(gu)); ts=tr.seller_id.to_numpy(); qs=q.seller_id.to_numpy()
    candidates,_=local_geometry(tr,q)
    local=np.full(len(q),gl); counts=np.zeros(len(q),int)
    for i in np.flatnonzero(qflex):
        near=candidates[i]; near=near[ts[near]!=qs[i]][:20]; counts[i]=len(near)
        if len(near): local[i]=b.median_weighted(gu,pit[near])
    t3=s11.copy(); t3[qflex]=b.quantile(ext,local)[qflex]
    t4=.5*s11+.5*t3
    assert np.isfinite([s11,t3,t4]).all() and np.array_equal(t3[~qflex],s11[~qflex])
    np.savez_compressed(out,idx=iv,id=d.id.iloc[iv].to_numpy(dtype=str),train_idx=it,
        S11=s11,T3=t3,T4=t4,local_level=local,neighbors=counts,pit_train=pit,
        seconds=time.perf_counter()-start)

def analyze():
    start=time.perf_counter(); d=load(); y=d.discount.to_numpy(float)
    n=len(d); preds={}; folds={}; counts={}; levels={}; timings=[]
    for seed in SEEDS:
        p={k:np.full(n,np.nan) for k in ('S11','T3','T4')}
        fids=np.zeros(n,int); ns=np.zeros(n,int); ls=np.full(n,np.nan)
        for f,(it,iv) in enumerate(KFold(5,shuffle=True,random_state=seed).split(d),1):
            with np.load(OUT/f'fold_{seed}_{f}.npz',allow_pickle=False) as z:
                assert np.array_equal(z['idx'],iv) and np.array_equal(z['train_idx'],it)
                assert np.array_equal(z['id'],d.id.iloc[iv].to_numpy(dtype=str))
                assert np.max(abs(z['T4']-.5*z['S11']-.5*z['T3']))<1e-10
                for k in p: p[k][iv]=z[k]
                ns[iv]=z['neighbors']; ls[iv]=z['local_level']; fids[iv]=f
                timings.append(float(z['seconds']))
        assert all(np.isfinite(v).all() for v in p.values())
        preds[seed]=p; folds[seed]=fids; counts[seed]=ns; levels[seed]=ls
    loss={s:{k:abs(y-v) for k,v in p.items()} for s,p in preds.items()}
    contrasts=[('S11','T3'),('S11','T4'),('T3','T4')]
    diffs=[]; names=[]
    for s in SEEDS:
        for r,a in contrasts:
            names.append(f'{s}_{r}_{a}'); diffs.append(loss[s][r]-loss[s][a])
    for r,a in contrasts:
        names.append(f'pooled_{r}_{a}')
        diffs.append(np.mean([loss[s][r]-loss[s][a] for s in SEEDS],axis=0))
    codes,labels=pd.factorize(d.seller_id.astype(str)); ng=len(labels); cnt=np.bincount(codes,minlength=ng)
    sums=np.stack([np.bincount(codes,weights=g,minlength=ng) for g in diffs])
    rng=np.random.default_rng(834400); draws=[]
    for _ in range(100):
        ix=rng.integers(0,ng,size=(50,ng))
        draws.append((sums[:,ix].sum(axis=2)/cnt[ix].sum(axis=1)).T)
    draws=np.concatenate(draws); a=.05/(2*len(names))
    comp={name:dict(gain=float(g.mean()),ci95_bonferroni=np.quantile(draws[:,j],[a,1-a]).tolist())
          for j,(name,g) in enumerate(zip(names,diffs))}
    masks=dict(tous=np.ones(n,bool),negociables=d.price_firm.eq(0).to_numpy(),
        fermes=d.price_firm.eq(1).to_numpy(),km_absent=d.km.isna().to_numpy(),
        anciens_negociables_sans_km=(d.price_firm.eq(0)&d.reg_year.le(2011)&d.km.isna()).to_numpy(),
        dealer=d.seller_type.eq('dealer').to_numpy(),private=d.seller_type.eq('private').to_numpy())
    per={}
    for s in SEEDS:
        p=preds[s]; l=loss[s]; f=folds[s]
        segment=lambda m:dict(n=int(m.sum()),mae={k:float(v[m].mean()) for k,v in l.items()},
            gain_T4=float((l['S11'][m]-l['T4'][m]).mean()))
        per[str(s)]=dict(mae={k:float(v.mean()) for k,v in l.items()},
            fold_mae={k:[float(v[f==i].mean()) for i in range(1,6)] for k,v in l.items()},
            fold_gains=[float((l['S11']-l['T4'])[f==i].mean()) for i in range(1,6)],
            segments={k:segment(m) for k,m in masks.items() if m.any()},
            cities={str(city):segment(np.asarray(ix,dtype=int) if False else
                np.isin(np.arange(n),ix)) for city,ix in d.groupby('city').groups.items()},
            coverage=int(((counts[s]>0)&masks['negociables']).sum()),
            mean_neighbors=float(counts[s][masks['negociables']].mean()))
    gains=[g for s in SEEDS for g in per[str(s)]['fold_gains']]
    passed=all(comp[f'{s}_S11_T4']['gain']>0 and comp[f'{s}_S11_T4']['ci95_bonferroni'][0]>0 for s in SEEDS)
    passed=passed and comp['pooled_S11_T4']['ci95_bonferroni'][0]>0 and sum(g>0 for g in gains)>=8
    result=dict(status='complete',criteria_passed=bool(passed),favorable_folds=sum(g>0 for g in gains),
        seeds=per,comparisons=comp,cpu_affinity_limit=b.CPU,worker_seconds=timings,
        manifest_sha256=sha(OUT/'MANIFESTE.md'),script_sha256=sha(Path(__file__)),
        train_sha256=sha(ROOT/'data/train.csv'),analysis_seconds=time.perf_counter()-start)
    write_json('results.json',result)
    print(json.dumps(dict(criteria_passed=passed,favorable_folds=result['favorable_folds'],
          comparisons=comp,mae={s:per[str(s)]['mae'] for s in SEEDS}),indent=2),flush=True)

def guarded_worker(seed,fold):
    out=OUT/f'fold_{seed}_{fold}.npz'; lock=OUT/f'lock_{seed}_{fold}.tmp'
    while not out.exists():
        try:
            fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY); os.close(fd)
        except FileExistsError:
            time.sleep(1); continue
        try:
            if not out.exists(): worker(seed,fold)
        finally:
            lock.unlink(missing_ok=True)
        return

if __name__=='__main__':
    if '--worker' in sys.argv: guarded_worker(int(sys.argv[-2]),int(sys.argv[-1]))
    elif '--analyze' in sys.argv: analyze()
    else: raise SystemExit('Utiliser --supervise')
