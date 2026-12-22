"""P83-bis : un seul pli externe, processus surveillé."""
import os, sys, subprocess, time, json, hashlib
from pathlib import Path

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]

if __name__=='__main__' and '--supervise' in sys.argv:
    try:
        p=subprocess.run([sys.executable,'-B','-X','utf8',str(Path(__file__).resolve())],
                         timeout=1100,check=False)
        sys.exit(p.returncode)
    except subprocess.TimeoutExpired:
        (OUT/'status.json').write_text(json.dumps(dict(status='timeout',limit_seconds=1100)),
                                      encoding='utf8')
        print('Arrêt au budget avant résultat complet.',flush=True)
        sys.exit(2)

def limit_cpu():
    if hasattr(os,'sched_getaffinity'):
        allowed=sorted(os.sched_getaffinity(0)); os.sched_setaffinity(0,allowed[:max(1,len(allowed)//2)])
        return max(1,len(allowed)//2)
    if os.name=='nt':
        import ctypes
        from ctypes import wintypes
        k=ctypes.WinDLL('kernel32',use_last_error=True)
        k.GetCurrentProcess.restype=wintypes.HANDLE
        k.GetProcessAffinityMask.argtypes=[wintypes.HANDLE,ctypes.POINTER(ctypes.c_size_t),ctypes.POINTER(ctypes.c_size_t)]
        k.SetProcessAffinityMask.argtypes=[wintypes.HANDLE,ctypes.c_size_t]
        h=k.GetCurrentProcess(); mask=ctypes.c_size_t(); system=ctypes.c_size_t()
        if not k.GetProcessAffinityMask(h,ctypes.byref(mask),ctypes.byref(system)):
            raise OSError('GetProcessAffinityMask')
        bits=[1<<i for i in range(8*ctypes.sizeof(mask)) if mask.value & (1<<i)]
        n=max(1,len(bits)//2)
        if not k.SetProcessAffinityMask(h,sum(bits[:n])): raise OSError('SetProcessAffinityMask')
        return n
    raise RuntimeError('Impossible de limiter l’affinité CPU')

CPU=limit_cpu()
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]=str(min(CPU,4)) if key=='OMP_NUM_THREADS' else '1'
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from scipy.spatial import cKDTree
from research.campagne_p28 import run_executed as p28
from research.campagne_p22 import run as p22
p22.PARAMS['n_jobs']=min(CPU,4)
p22.PARAMS['verbosity']=-1

SHA='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'

def cdf_interval(z,y):
    """CDF gauche et droite de la loi définie par interpolation des quantiles."""
    p0=z['p0']; L=p0+(1-p0)*z['pm']; n=len(y)
    us=np.column_stack([np.zeros(n),p0,L,L,L[:,None]+(1-L[:,None])*p22.LEVELS,np.ones(n)])
    vs=np.column_stack([np.zeros(n),np.zeros(n),np.full(n,.3),z['lo'],z['q'],z['hi']])
    assert np.all(np.diff(vs,axis=1)>=-1e-10) and np.all(np.diff(us,axis=1)>=-1e-10)
    left=np.empty(n); right=np.empty(n)
    for i in range(n):
        v=vs[i]; u=us[i]; t=y[i]
        a=np.searchsorted(v,t,side='left'); b=np.searchsorted(v,t,side='right')
        if a<b:
            left[i]=u[a]; right[i]=u[b-1]
        elif a==0: left[i]=right[i]=0.
        elif a==len(v): left[i]=right[i]=1.
        else:
            t0=u[a-1]+(t-v[a-1])/(v[a]-v[a-1])*(u[a]-u[a-1])
            left[i]=right[i]=t0
    return left,right

def quantile(z,u):
    L=z['p0']+(1-z['p0'])*z['pm']; u=np.broadcast_to(u,L.shape)
    out=np.zeros(len(L))
    for i in range(len(L)):
        if u[i]<=z['p0'][i]: continue
        if u[i]<=L[i]: out[i]=.3; continue
        tau=(u[i]-L[i])/(1-L[i]) if L[i]<1 else 0.
        out[i]=np.interp(tau,np.r_[0.,p22.LEVELS,1.],np.r_[z['lo'][i],z['q'][i],z['hi'][i]])
    return out

def median_weighted(global_u,local_u):
    if not len(local_u): return float(np.median(global_u))
    values=np.r_[global_u,local_u]
    weights=np.r_[np.full(len(global_u),5/len(global_u)),np.ones(len(local_u))]
    order=np.argsort(values,kind='stable')
    return float(values[order[np.searchsorted(np.cumsum(weights[order]),weights.sum()/2)]])

def main():
    start=time.perf_counter(); p28.DEADLINE=start+1050
    path=ROOT/'data/train.csv'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==SHA
    d=pd.read_csv(path); y=d.discount.to_numpy(float)
    assert len(d)==5000 and d.id.is_unique
    it,iv=next(KFold(5,shuffle=True,random_state=220319).split(d))
    tr=d.iloc[it].copy().reset_index(drop=True); q=d.iloc[iv].copy().reset_index(drop=True)
    with np.load(ROOT/'research/campagne_p45/oof_aligned.npz',allow_pickle=False) as z:
        assert np.array_equal(z['id'],d.id.to_numpy(dtype=str))
        assert np.array_equal(np.flatnonzero(z['fold']==1),iv)
        s11=z['adaptive'][iv].copy()
    with np.load(ROOT/'research/campagne_p28/fold_1.npz',allow_pickle=False) as z:
        assert np.array_equal(z['idx'],iv)
        ext={k:z['raw_'+k].copy() for k in ('p0','pm','q','lo','hi','amount')}
    with np.load(ROOT/'research/campagne_p22/fold_1.npz',allow_pickle=False) as z:
        assert np.array_equal(z['idx'],iv)
        assert np.max(abs(ext['p0']-z['p0_shared']))<1e-9
        assert np.max(abs(ext['pm']-z['pm_shared']))<1e-9
        parity=float(np.max(abs(ext['amount']-z['shared'])))
        assert parity<1e-9
    pit=np.full(len(tr),np.nan); rng=np.random.default_rng(830830)
    for j,(ia,ib) in enumerate(KFold(3,shuffle=True,random_state=830219).split(tr)):
        if time.perf_counter()>p28.DEADLINE: raise TimeoutError('Budget du pilote')
        pred=p28.raw(tr.iloc[ia].copy(),tr.iloc[ib].copy(),3000+j)
        left,right=cdf_interval(pred,tr.discount.to_numpy(float)[ib])
        pit[ib]=left+rng.random(len(ib))*(right-left)
        print('Sous-pli',j+1,'terminé en',round(time.perf_counter()-start,1),'s',flush=True)
    assert np.isfinite(pit).all()
    flex=tr.price_firm.eq(0).to_numpy(); global_u=pit[flex]
    global_level=float(np.median(global_u))
    qflex=q.price_firm.eq(0).to_numpy()
    # Same city, different seller, <= 0.04 degrees, up to 20 neighbours.
    candidates=[np.array([],dtype=int) for _ in range(len(q))]
    city_rows={}
    for city,ix in tr[flex].groupby('city').groups.items():
        ix=np.asarray(ix); city_rows[city]=ix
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
    ts=tr.seller_id.to_numpy(); qs=q.seller_id.to_numpy()
    def levels(mapping=None):
        out=np.full(len(q),global_level); counts=np.zeros(len(q),int)
        for i in np.flatnonzero(qflex):
            near=candidates[i]
            if mapping is not None: near=mapping[near]
            near=near[ts[near]!=qs[i]][:20]
            counts[i]=len(near)
            if len(near): out[i]=median_weighted(global_u,pit[near])
        return out,counts
    local,counts=levels()
    t1=ext['amount'].copy()
    t2=s11.copy(); t3=s11.copy()
    t2[qflex]=quantile(ext,global_level)[qflex]
    t3[qflex]=quantile(ext,local)[qflex]
    t4=.5*s11+.5*t3
    globalblend=.5*s11+.5*t2
    preds={'T0':s11,'T1':t1,'T2':t2,'T3':t3,'T4':t4,'S11_T2':globalblend}
    yy=y[iv]; losses={k:abs(yy-v) for k,v in preds.items()}
    masks={'tous':np.ones(len(q),bool),'negociables':qflex,'fermes':~qflex,
           'anciens_negociables_sans_km':qflex & q.reg_year.le(2011).to_numpy() & (q.km.isna()|q.km.eq(0)).to_numpy(),
           'km_absent':(q.km.isna()|q.km.eq(0)).to_numpy(),
           'dealer':q.seller_type.eq('dealer').to_numpy(),'private':q.seller_type.eq('private').to_numpy()}
    segments={name:{'n':int(m.sum()),**{k:float(v[m].mean()) for k,v in losses.items()}}
              for name,m in masks.items() if m.any()}
    codes,labels=pd.factorize(q.seller_id.astype(str)); ng=len(labels)
    cnt=np.bincount(codes,minlength=ng); brng=np.random.default_rng(830831)
    comparisons={}
    for ref,alt in [('T0','T1'),('T1','T2'),('T2','T3'),('T0','T3'),('T0','T4'),('S11_T2','T4')]:
        gain=losses[ref]-losses[alt]; sums=np.bincount(codes,weights=gain,minlength=ng)
        draws=[]
        for _ in range(40):
            ix=brng.integers(0,ng,size=(50,ng))
            draws.extend(sums[ix].sum(axis=1)/cnt[ix].sum(axis=1))
        comparisons[ref+'_'+alt]=dict(gain=float(gain.mean()),ci95=np.quantile(draws,[.025,.975]).tolist())
    null=[]
    for _ in range(99):
        mapping=np.arange(len(tr))
        for ix in city_rows.values(): mapping[ix]=rng.permutation(ix)
        lev,_=levels(mapping)
        pp=s11.copy(); pp[qflex]=quantile(ext,lev)[qflex]
        null.append(float((losses['T2']-abs(yy-pp)).mean()))
    null=np.asarray(null); observed=float((losses['T2']-losses['T3']).mean())
    result=dict(status='complete',fold=1,seed=220319,cpu_affinity_limit=CPU,parity_max=parity,
        n=len(q),inner_folds=3,global_level=global_level,local_coverage=int((qflex&(counts>0)).sum()),
        mean_neighbors=float(counts[qflex].mean()),segments=segments,comparisons=comparisons,
        coordinate_control=dict(permutations=99,observed=observed,null_mean=float(null.mean()),
          null_interval=np.quantile(null,[.025,.975]).tolist(),p_upper=float((1+(null>=observed).sum())/100)),
        seconds=time.perf_counter()-start)
    np.savez_compressed(OUT/'pilot.npz',idx=iv,id=q.id.to_numpy(dtype=str),pit_train=pit,
        train_idx=it,local_level=local,neighbors=counts,**preds)
    (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    (OUT/'status.json').write_text(json.dumps(dict(status='complete')),encoding='utf8')
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__': main()
