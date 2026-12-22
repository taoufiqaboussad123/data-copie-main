from pathlib import Path
import sys,importlib.util
R=Path(__file__).resolve().parents[1];spec=importlib.util.spec_from_file_location('core',R/'p114_work/run.py');core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
import numpy as np,pandas as pd
CONFIG={129:[('single','nonlinear'),('multi','single'),('single_pool','nonlinear_pool'),('multi_pool','nonlinear_pool'),('multi_pool','single_pool')],130:[('density','nonlinear'),('composition','density'),('density_pool','nonlinear_pool'),('composition_pool','nonlinear_pool')],131:[('local','nonlinear'),('contrast','nonlinear'),('local_pool','nonlinear_pool'),('contrast_pool','nonlinear_pool')],133:[('adaptive_global_pool','contrast_pool'),('adaptive_regime_pool','contrast_pool'),('adaptive_global_pool','nonlinear_pool'),('adaptive_regime_pool','nonlinear_pool')]}
for stage in map(int,sys.argv[1:]):
    D=R/f'p{stage}_work';O=R/f'deliverables/P{stage}'
    r=pd.concat([pd.read_csv(p) for p in sorted(D.glob('group_*.csv'))],ignore_index=True);assert r.idx.is_unique
    d=core.d.iloc[r.idx];assert np.array_equal(r.id,d.id) and np.allclose(r.y,d.discount)
    r['priority']=(d.price_firm.eq(0)&d.km.notna()).to_numpy()
    r.to_csv(O/f'P{stage}_OOF.csv',index=False)
    rows=[]
    for scope,z in [('pooled',r),*list(r.groupby('fold')),('priority',r[r.priority]),('other',r[~r.priority])]:
        for k,c in CONFIG[stage]:
            g=abs(z.y-z[c])-abs(z.y-z[k]);lo,hi=core.ci(z,g)
            rows.append(dict(scope=scope,model=k,control=c,n=len(z),mae=abs(z.y-z[k]).mean(),control_mae=abs(z.y-z[c]).mean(),gain=g.mean(),ci_lo=lo,ci_hi=hi))
    a=pd.DataFrame(rows);a.to_csv(O/f'P{stage}_RESULTS.csv',index=False);print(stage,a[a.scope.isin(['pooled','priority'])].to_string(index=False))
