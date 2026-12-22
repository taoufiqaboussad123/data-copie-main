"""Transfer a P131 geographic contrast as a delta, not a blend of medians."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,importlib.util
R=Path(__file__).resolve().parents[1]
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
p=load('p131_core',R/'p131_work/run.py');core=p.core;cal=p.cal
import numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
D=R/'p132_work';O=R/'deliverables/P132'
def job(s):
    d=core.d
    with np.load(R/f'p112_work/import/p110_hist_{s}_1/fresh_cdf.npz') as z:ext={k:z[k] for k in z.files}
    it,iv=ext['it'],ext['iv'];tr,q=d.iloc[it],d.iloc[iv]
    zi,zq,levels=core.read_p110(s,it,iv);A,B=cal.contextual(tr,q,zi,zq);v,u=cal.knots(zi,levels);F=cal.grid_fast(v,u,cal.CUT)
    Y=(tr.discount.to_numpy()[:,None]<=cal.CUT[None,:]+1e-10).astype(float)
    meta=p.crossfit(A,F,Y,tr);loc,con,eff=p.field(tr,q,A,B,Y-meta)
    with np.load(R/f'p117_work/cdf_{s}.npz') as z:
        assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv);base=z['F'].astype(float)
    x=p.correct(base,loc);z=p.correct(base,con)
    a=pd.read_csv(R/f'p117_work/pilot_{s}.csv');assert np.array_equal(a.idx,iv) and np.array_equal(a.id,q.id) and np.allclose(a.y,q.discount)
    assert np.max(abs(cal.median(base)-a.P116))<1e-4
    a['local']=cal.median(x);a['contrast']=cal.median(z);a['delta']=a.contrast-a.P116
    priority=(q.price_firm.eq(0)&q.km.notna()).to_numpy();flex=q.price_firm.eq(0).to_numpy()
    a['priority']=priority
    a['P104T_half_known']=np.maximum(0,a.P104T+.5*priority*a.delta)
    a['P104T_full_known']=np.maximum(0,a.P104T+priority*a.delta)
    a['P104T_half_flex']=np.maximum(0,a.P104T+.5*flex*a.delta)
    a.to_csv(D/f'pilot_{s}.csv',index=False);np.savez_compressed(D/f'cdf_{s}.npz',it=it,iv=iv,grid=cal.GRID,local=x.astype('float32'),contrast=z.astype('float32'),meta=meta.astype('float32'),cuts=cal.CUT,eff=eff)
    print(s,{k:float(abs(a.y-a[k]).mean()) for k in ['P116','local','contrast','P104T','P104T_half_known','P104T_full_known','P104T_half_flex']},flush=True)
    return a
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as ex:o=pd.concat(list(ex.map(job,core.SEEDS)),ignore_index=True)
    o.to_csv(O/'P132_OOF.csv',index=False);rows=[]
    for scope,z in [('pooled',o),*list(o.groupby('seed')),('priority',o[o.priority])]:
        for k,c in [('local','P116'),('contrast','P116'),('P104T_half_known','P104T'),('P104T_full_known','P104T'),('P104T_half_flex','P104T')]:
            g=abs(z.y-z[c])-abs(z.y-z[k]);lo,hi=core.ci(z,g)
            rows.append(dict(scope=scope,model=k,control=c,n=len(z),n_unique=z.idx.nunique(),mae=abs(z.y-z[k]).mean(),control_mae=abs(z.y-z[c]).mean(),gain=g.mean(),ci_lo=lo,ci_hi=hi))
    res=pd.DataFrame(rows);res.to_csv(O/'P132_RESULTS.csv',index=False);print(res.to_string(index=False),flush=True)
