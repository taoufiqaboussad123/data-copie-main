"""P119: inductive market graph + raw-CDF calibration, fixed P116 protocol.
Only covariates are used in graph; same-seller candidates excluded.
Compare same grouping, same CDF pool, same hyperparameters.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,importlib.util,json
R=Path(__file__).resolve().parents[1]
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
core=load('p114_core',R/'p114_work/run.py')
cal=load('p116_core',R/'p116_work/run.py')
sys.path.insert(0,str(R/'p103_work'))
from market_graph import graph
import numpy as np,pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from concurrent.futures import ProcessPoolExecutor
D=R/'p119_work';O=R/'deliverables/P119'
def job(f):
    it,iv,zi,zq,ext=cal.read_archive(f);d=core.d;tr,q=d.iloc[it],d.iloc[iv]
    assert not set(tr.seller_id)&set(q.seller_id)
    # Reverify archive nesting and group purity before using inner predictions.
    reg=json.loads((R/f'p111_work/p110_import/p110_fresh_group{f}/inner_registry.json').read_text())
    for j,o in enumerate(reg,1):
        ia,ib=np.array(o['train_idx']),np.array(o['valid_idx'])
        assert np.array_equal(np.sort(np.r_[ia,ib]),it) and not set(d.iloc[ia].seller_id)&set(d.iloc[ib].seller_id)
        with np.load(R/f'p111_work/p110_import/p110_fresh_group{f}/inner_{j}.npz') as z:
            assert np.array_equal(z['train_idx'],ia) and np.array_equal(z['idx'],ib)
    rt=tr.drop(columns=['discount','id']);rq=q.drop(columns=['discount','id'])
    g=graph(rt,rt);h=graph(rt,rq)
    assert g.shape[1]==h.shape[1]
    A,B=cal.contextual(tr,q,zi,zq);A=np.c_[A,g];B=np.c_[B,h]
    v,u=cal.knots(zi,ext['levels']);Ft=cal.grid_fast(v,u,cal.CUT)
    y=tr.discount.to_numpy();Y=(y[:,None]<=cal.CUT[None,:]+1e-10).astype(np.int8)
    widths=np.r_[np.diff(cal.CUT),2.]
    w=widths[None,:]*(.30+np.exp(-((Ft-.5)/.28)**2));w=w.ravel();w=w/w.mean()
    X=cal.expand(A,Ft,cal.CUT)
    m=HistGradientBoostingClassifier(max_iter=180,max_leaf_nodes=15,max_depth=4,min_samples_leaf=200,learning_rate=.055,l2_regularization=15,monotonic_cst=[0]*(X.shape[1]-2)+[1,1],early_stopping=False,random_state=116)
    m.fit(X,Y.ravel(),sample_weight=w)
    F=np.concatenate([m.predict_proba(cal.expand(a,b,cal.GRID))[:,1].reshape(len(a),len(cal.GRID)) for a,b in zip(np.array_split(B,16),np.array_split(ext['F_raw'],16))])
    assert np.isfinite(F).all() and (np.diff(F,axis=1)>=-1e-8).all()
    F[:,-1]=1.
    with np.load(R/f'p106_work/group_cdf_{f}.npz') as z:
        assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv)
        F106=z['pool_control'].astype(float)
    with np.load(R/f'p116_work/cdf_{f}.npz') as z:
        assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv) and np.array_equal(z['grid'],cal.GRID)
        F116=z['F'].astype(float)
    a=pd.read_csv(R/f'p116_work/group_{f}.csv')
    assert np.array_equal(a.idx,iv) and np.array_equal(a.id,q.id) and np.allclose(a.y,q.discount)
    a['graph_nonlinear']=cal.median(F);a['graph_pool']=cal.median(.5*(F106+F))
    # A fixed diverse CDF pool, not weight fitted on validation.
    a['graph_diverse_pool']=cal.median(.5*F106+.25*F+.25*F116)
    a.to_csv(D/f'group_{f}.csv',index=False);np.savez_compressed(D/f'cdf_{f}.npz',it=it,iv=iv,grid=cal.GRID,F=F.astype('float32'))
    print(f,{k:float(abs(a.y-a[k]).mean()) for k in ['nonlinear','nonlinear_pool','graph_nonlinear','graph_pool','graph_diverse_pool']},flush=True)
    return a
if __name__=='__main__':
    fs=[int(x) for x in sys.argv[1:]] or [1,3]
    with ProcessPoolExecutor(max_workers=min(2,len(fs))) as ex:list(ex.map(job,fs))
