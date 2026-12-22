"""Local test: replay P116/P133 from cached raw distributions; no LightGBM training."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,importlib.util,json
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(R/'p111_work'))
import response_cal as c
import p139_nested_p110 as s
d=pd.read_csv(R/'artifacts/data/train.csv',usecols=lambda x:x!='n_messages')
def check(f):
    it,iv,zi,zq,ext=c.read_archive(f);tr,q=d.iloc[it],d.iloc[iv]
    A,B=c.contextual(tr,q,zi,zq);v,u=c.knots(zi,ext['levels']);F=s.grid_fast(v,u,s.CUT)
    Q=ext['F_raw'];base=s.fit_meta(A,B,F,Q,tr.discount.to_numpy(),c.GRID)
    def get(path,key):
        with np.load(R/path) as z:
            assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv)
            return z[key].astype(float)
    old=get(f'p116_work/cdf_{f}.npz','F');M=get(f'p131_work/cdf_{f}.npz','meta');p133=get(f'p133_work/cdf_{f}.npz','regime_cdf')
    pred,_=s.correction(tr,q,A,B,M,old,c.GRID)
    e1=np.max(abs(base-old));e2=np.max(abs(pred-p133));assert e1<=1e-6 and e2<=1e-6,(e1,e2)
    return dict(fold=f,P116_float32_max=float(e1),P133_float32_max=float(e2))
if __name__=='__main__':
    print(json.dumps([check(1),check(3)],indent=2))
