import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,importlib.util
R=Path(__file__).resolve().parents[1]
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
core=load('p114_core',R/'p114_work/run.py')
cal=load('p116_core',R/'p116_work/run.py')
from sklearn.ensemble import HistGradientBoostingClassifier
import numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
D=R/'p117_work';O=R/'deliverables/P117'
def job(s):
    d=core.d
    with np.load(R/f'p112_work/import/p110_hist_{s}_1/fresh_cdf.npz',allow_pickle=False) as z:ext={k:z[k] for k in z.files}
    it,iv=ext['it'],ext['iv'];tr,q=d.iloc[it],d.iloc[iv]
    zi,zq,levels=core.read_p110(s,it,iv);A,B=cal.contextual(tr,q,zi,zq);v,u=cal.knots(zi,levels);Ft=cal.grid_fast(v,u,cal.CUT)
    y=tr.discount.to_numpy();Y=(y[:,None]<=cal.CUT[None,:]+1e-10).astype(np.int8)
    widths=np.r_[np.diff(cal.CUT),2.]
    w=widths[None,:]*(.30+np.exp(-((Ft-.5)/.28)**2));w=w.ravel();w=w/w.mean()
    X=cal.expand(A,Ft,cal.CUT)
    m=HistGradientBoostingClassifier(max_iter=180,max_leaf_nodes=15,max_depth=4,min_samples_leaf=200,learning_rate=.055,l2_regularization=15,monotonic_cst=[0]*(X.shape[1]-2)+[1,1],early_stopping=False,random_state=116)
    m.fit(X,Y.ravel(),sample_weight=w)
    F=np.concatenate([m.predict_proba(cal.expand(a,b,cal.GRID))[:,1].reshape(len(a),len(cal.GRID)) for a,b in zip(np.array_split(B,16),np.array_split(ext['F_raw'],16))])
    assert np.isfinite(F).all() and (np.diff(F,axis=1)>=-1e-8).all();F[:,-1]=1.
    a=pd.read_csv(R/f'p112_work/import/p110_hist_{s}_1/oof.csv')
    assert np.array_equal(a.idx,iv) and np.array_equal(a.id,q.id) and np.allclose(a.y,q.discount)
    base=core.read_csv(R/f'deliverables/P104/oof_P104_{s}.csv',iv,q).P103T_P104
    assert np.allclose(a.P104T,base,rtol=0,atol=1e-12)
    a['P116']=cal.median(F)
    mask=((q.km.notna()&q.reg_year.le(2007))|(q.km.isna()&q.price_firm.eq(0))).to_numpy()
    a['P117_route']=np.where(mask,.7*a.P104T+.3*a.P116,a.P104T)
    a['seller_id']=q.seller_id.to_numpy();a['seed']=s;a.to_csv(D/f'pilot_{s}.csv',index=False)
    np.savez_compressed(D/f'cdf_{s}.npz',it=it,iv=iv,grid=cal.GRID,F=F.astype('float32'))
    print(s,{k:float(abs(a.y-a[k]).mean()) for k in ['fresh_context','P116','P104T','P104T_fresh_context_route','P117_route']},flush=True)
    return a
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as ex:r=pd.concat(list(ex.map(job,core.SEEDS)),ignore_index=True)
    r.to_csv(O/'P117_OOF.csv',index=False);rows=[]
    for scope,z in [('pooled',r),*list(r.groupby('seed'))]:
        for m,c in [('P116','fresh_context'),('P117_route','P104T'),('P104T_fresh_context_route','P104T')]:
            g=abs(z.y-z[c])-abs(z.y-z[m]);lo,hi=core.ci(z,g)
            rows.append(dict(scope=scope,model=m,control=c,n=len(z),n_unique=z.idx.nunique(),mae=abs(z.y-z[m]).mean(),control_mae=abs(z.y-z[c]).mean(),gain=g.mean(),ci_lo=lo,ci_hi=hi))
    a=pd.DataFrame(rows);a.to_csv(O/'P117_RESULTS.csv',index=False);print(a.to_string(index=False),flush=True)
