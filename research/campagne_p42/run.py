"""P42. python -B -m research.campagne_p42.run pilot|full"""
from . import model as m
from pathlib import Path
import hashlib, json, sys, time
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p, data):
    p.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')


def load():
    path = ROOT/'data/train.csv'
    assert sha(path)=='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
    d = pd.read_csv(path,usecols=lambda c:c!='n_messages')
    assert len(d)==5000 and d.id.is_unique and 'n_messages' not in d
    with np.load(ROOT/'research/campagne_p31/oof_aligned.npz',allow_pickle=False) as z:
        assert np.array_equal(z['id'],d.id) and np.array_equal(z['idx'],np.arange(len(d)))
        s9,fold = z['s9'].copy(),z['fold'].copy()
    splits = list(KFold(5,shuffle=True,random_state=220319).split(d))
    for j,(_,iv) in enumerate(splits,1):
        assert np.array_equal(np.flatnonzero(fold==j),iv)
        with np.load(ROOT/f'research/campagne_p22/fold_{j}.npz',allow_pickle=False) as z:
            assert np.array_equal(z['idx'],iv)
            assert np.max(abs(s9[iv]-.75*z['s8']-.25*z['shared']))<1e-10
    assert abs(abs(d.discount.to_numpy()-s9).mean()-3.0999196723445186)<1e-10
    return d,s9,splits


def run_one(d,it,iv,fold,deadline,check=False):
    start=time.perf_counter()
    tr=d.iloc[it].copy(); q=d.iloc[iv].copy(); q['discount']=np.nan
    et,eq=m.p36.economic(tr,q,fold)
    x,v,y,xx,vv=m.prepare(tr,q,et,eq)
    if check:
        q2=q.copy(); q2['discount']=12345.
        _,_,_,xx2,vv2=m.prepare(tr,q2,et,eq)
        assert np.array_equal(xx,xx2) and np.array_equal(vv,vv2)
    out={}; info={}
    for name,full in [('base',False),('full',True)]:
        pred,prob,diag=m.fit(x,v,y,xx,vv,full,deadline,check)
        out[name]=pred; out[name+'_prob']=prob; info[name]=diag
    return out,info,time.perf_counter()-start


def main():
    start=time.perf_counter(); mode=sys.argv[1]
    d,s9,splits=load()
    if mode=='pilot':
        if (OUT/'pilot.json').exists(): raise FileExistsError('Pilote déjà archivé')
        it,iv=train_test_split(splits[0][0],test_size=.2,random_state=350001)
        out,info,seconds=run_one(d,it,iv,1,start+1450,True)
        flex=d.iloc[iv].price_firm.eq(0).to_numpy(); y=d.discount.to_numpy()[iv][flex]
        const=float(np.median(d.iloc[it].loc[lambda z:z.price_firm.eq(0),'discount']))
        metrics={}
        for k in ('base','full'):
            b=m.brier(y,out[k+'_prob'][flex])
            metrics[k]=dict(mae=float(abs(y-out[k][flex]).mean()),integrated_brier_3_15=m.integrated_3_15(b))
        const_mae=float(abs(y-const).mean())
        elapsed=time.perf_counter()-start
        projection=1.2*5*seconds*(4000/3200)**2
        go=(elapsed+projection<1500 and metrics['full']['mae']<const_mae and
            (metrics['full']['mae']<metrics['base']['mae'] or
             metrics['full']['integrated_brier_3_15']<metrics['base']['integrated_brier_3_15']))
        save(OUT/'pilot.json',dict(seconds=elapsed,fold_seconds=seconds,projection_seconds=projection,
             go=bool(go),constant_mae=const_mae,metrics=metrics,diagnostics=info))
        print('PILOT',json.dumps(dict(seconds=elapsed,projection=projection,go=bool(go),metrics=metrics)),flush=True)
    elif mode=='full':
        pilot=json.loads((OUT/'pilot.json').read_text(encoding='utf8'))
        if not pilot['go'] or list(OUT.glob('fold_*.npz')): raise RuntimeError('Porte fermée ou archives existantes')
        deadline=start+1500-pilot['seconds']-15
        info=[]
        for j,(it,iv) in enumerate(splits,1):
            if time.perf_counter()>deadline: raise TimeoutError('Budget')
            out,diag,sec=run_one(d,it,iv,j,deadline)
            np.savez_compressed(OUT/f'fold_{j}.npz',idx=iv,s9=s9[iv],**out)
            info.append(dict(fold=j,seconds=sec,diagnostics=diag))
            save(OUT/'progress.json',dict(folds=info,seconds=time.perf_counter()-start))
            print('PLI',j,round(sec,2),flush=True)
        save(OUT/'run_info.json',dict(seconds=time.perf_counter()-start+pilot['seconds'],folds=info,
             seed=220319,reserved_seeds_used=[],sha256={p:sha(OUT/p) for p in ('model.py','run.py','PROTOCOLE.md')}))
    else: raise ValueError(mode)


if __name__=='__main__': main()
