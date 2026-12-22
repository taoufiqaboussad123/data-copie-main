"""Summarize fixed P119/P120 pilot without post-hoc weight selection."""
from pathlib import Path
import sys,importlib.util
R=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('core',R/'p114_work/run.py');core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
import numpy as np,pandas as pd
for stage,stem in [(119,'graph'),(120,'factorized')]:
    D=R/f'p{stage}_work';O=R/f'deliverables/P{stage}';r=pd.concat([pd.read_csv(D/f'group_{f}.csv') for f in [1,3]],ignore_index=True)
    assert r.idx.is_unique and len(r)==2205
    r.to_csv(O/f'P{stage}_OOF.csv',index=False);rows=[]
    direct='graph_nonlinear' if stage==119 else 'factorized'
    for scope,z in [('pooled',r),*list(r.groupby('fold'))]:
        for k,c in [(direct,'nonlinear'),(stem+'_pool','nonlinear_pool'),(stem+'_diverse_pool','nonlinear_pool')]:
            g=abs(z.y-z[c])-abs(z.y-z[k]);lo,hi=core.ci(z,g)
            rows.append(dict(scope=scope,model=k,control=c,n=len(z),mae=abs(z.y-z[k]).mean(),control_mae=abs(z.y-z[c]).mean(),gain=g.mean(),ci_lo=lo,ci_hi=hi))
    a=pd.DataFrame(rows);a.to_csv(O/f'P{stage}_RESULTS.csv',index=False);print(stage,a.to_string(index=False))
