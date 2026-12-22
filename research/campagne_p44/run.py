"""Confirmation imbriquée de la règle géographique P43."""
import os
import ctypes


def limit_cpu():
    if os.name != 'nt':
        available = sorted(os.sched_getaffinity(0))
        chosen = available[:max(1, len(available)//2)]
        os.sched_setaffinity(0, chosen)
        return len(available), len(chosen)
    from ctypes import wintypes
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.GetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
    kernel.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
    handle = kernel.GetCurrentProcess()
    process, system = ctypes.c_size_t(), ctypes.c_size_t()
    if not kernel.GetProcessAffinityMask(handle, ctypes.byref(process), ctypes.byref(system)):
        raise ctypes.WinError(ctypes.get_last_error())
    bits = [1 << i for i in range(ctypes.sizeof(process)*8) if process.value & (1 << i)]
    chosen = bits[:max(1, len(bits)//2)]
    if not kernel.SetProcessAffinityMask(handle, sum(chosen)):
        raise ctypes.WinError(ctypes.get_last_error())
    return len(bits), len(chosen)


CPU = limit_cpu()
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

from pathlib import Path
import hashlib
import json
import time
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits
from research.submission8.prepare import predict
from research.campagne_p22 import run as p22

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
TRAIN_SHA = 'a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'


def correction(train, query, baseline):
    result = baseline.copy()
    counts = np.zeros(len(query), dtype=int)
    for city, positions in query.groupby('city').indices.items():
        ref = train[train.city.eq(city) & train.price_firm.eq(0)]
        if ref.empty:
            continue
        q = query.iloc[positions]
        dist = np.hypot(q.lat.to_numpy()[:,None] - ref.lat.to_numpy(),
                        q.lon.to_numpy()[:,None] - ref.lon.to_numpy())
        neighbors = (dist < .02) & (q.seller_id.to_numpy()[:,None] != ref.seller_id.to_numpy())
        n = neighbors.sum(axis=1)
        mean = np.divide(neighbors @ ref.discount.to_numpy(float), n,
                         out=np.zeros(len(n)), where=n>0)
        use = q.price_firm.eq(0).to_numpy() & (n>0)
        delta = .5*n/(n+5)*(mean-ref.discount.mean())
        result[positions[use]] = np.clip(baseline[positions[use]]+delta[use],0,100)
        counts[positions] = n
    return result, counts


def run(seed, fold):
    path = ROOT/'data/train.csv'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == TRAIN_SHA
    data = pd.read_csv(path, usecols=lambda c:c!='n_messages')
    assert len(data)==5000 and data.id.is_unique
    splits = list(KFold(5,shuffle=True,random_state=seed).split(data))
    it, iv = splits[fold-1]
    assert not np.intersect1d(it, iv).size
    train = data.iloc[it].copy().reset_index(drop=True)
    query = data.iloc[iv].copy().reset_index(drop=True)
    query['discount'] = np.nan
    start = time.perf_counter()
    with threadpool_limits(limits=1):
        branches = [predict(train,query,fold,mode) for mode in ('A','historical','diversified')]
        s8 = (branches[0]+(branches[1]+branches[2])/2)/2
        a,b,identity = p22.features(train,query,fold)
        shared,_,_ = p22.distribution(a,b,train.discount.to_numpy(float),
            np.ones(len(train),bool),fold,1,time.perf_counter()+3600)
        baseline = .75*s8+.25*shared
        corrected, counts = correction(train,query,baseline)
    assert np.isfinite(baseline).all() and np.isfinite(corrected).all() and identity<=1e-3
    assert np.array_equal(corrected[query.price_firm.eq(1)],baseline[query.price_firm.eq(1)])
    out=OUT/f'fold_{seed}_{fold}.npz'
    if out.exists(): raise FileExistsError(out)
    np.savez_compressed(out,idx=iv,id=data.id.iloc[iv].to_numpy(dtype=str),s9=baseline,
                        corrected=corrected,neighbors=counts)
    print(seed,fold,'seconds',round(time.perf_counter()-start,1),'CPU',CPU,flush=True)


if __name__ == '__main__':
    seed,fold=map(int,sys.argv[1:])
    assert seed in (8173,9029) and 1<=fold<=5
    run(seed,fold)
