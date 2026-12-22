"""P79, single outer split. Run with python -B -m research.campagne_p79.nested."""
import sys,os,time,subprocess,hashlib
from pathlib import Path
from research.campagne_p44.run import CPU,ROOT
assert 0 < CPU[1] <= CPU[0]/2
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits
OUT=Path(__file__).resolve().parent
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def data():
    path=ROOT/'data/train.csv'
    assert sha(path)=='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
    d=pd.read_csv(path,usecols=lambda k:k!='n_messages')
    it,iv=next(KFold(5,shuffle=True,random_state=220319).split(d))
    assert len(it)==4000 and len(iv)==1000 and not np.intersect1d(it,iv).size
    splits=[(it[a],it[b]) for a,b in KFold(3,shuffle=True,random_state=790001).split(it)]
    assert np.array_equal(np.sort(np.concatenate([b for a,b in splits])),it)
    return d,it,iv,splits

def worker(j):
    from research.campagne_p53.run import s11_predict
    start=time.monotonic()
    d,it,iv,splits=data()
    a,b=splits[j-1]
    assert np.array_equal(np.sort(np.r_[a,b]),it)
    d.loc[iv,'discount']=np.nan
    tr=d.iloc[a].copy().reset_index(drop=True)
    query=d.iloc[b].copy().reset_index(drop=True)
    query['discount']=np.nan
    assert tr.discount.notna().all() and query.discount.isna().all()
    print('start',j,len(a),len(b),CPU,flush=True)
    with threadpool_limits(1):
        cp=s11_predict(tr,query,1)
    assert np.isfinite(cp).all() and ((cp>=0)&(cp<=100)).all()
    with (OUT/f'inner_{j}.npz').open('xb') as file:
        np.savez_compressed(file,fit=a,cal=b,base=cp,cpu=CPU,seconds=time.monotonic()-start)
    print('finished',j,round(time.monotonic()-start,2),flush=True)

if __name__=='__main__':
    if len(sys.argv)==2:
        j=int(sys.argv[1]);assert j in (1,2,3);worker(j)
    else:
        assert not list(OUT.glob('inner_*.npz'))
        print('Parent CPU',CPU,'time',time.time(),flush=True)
        start=time.monotonic()
        procs=[]
        try:
            for j in (1,2,3):
                procs.append(subprocess.Popen([sys.executable,'-B','-m','research.campagne_p79.nested',str(j)],cwd=ROOT))
            while any(p.poll() is None for p in procs):
                if time.monotonic()-start>590:raise TimeoutError('Stop P79')
                if any(p.returncode not in [None,0] for p in procs):raise RuntimeError('inner block failed')
                time.sleep(1)
            assert all(p.returncode==0 for p in procs)
            print('elapsed',time.monotonic()-start,flush=True)
        finally:
            for p in procs:
                if p.poll() is None:p.kill()
