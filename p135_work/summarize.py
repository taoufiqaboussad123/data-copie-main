from pathlib import Path
import sys,importlib.util
R=Path(__file__).resolve().parents[1];spec=importlib.util.spec_from_file_location('core',R/'p114_work/run.py');core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
import numpy as np,pandas as pd
CONFIG={135:[('raw135_pool','nonlinear_pool'),('meta135_pool','raw135_pool'),('meta135_pool','nonlinear_pool'),('corrected135','meta135'),('corrected135_pool','meta135_pool'),('corrected135_pool','nonlinear_pool'),('transfer135_pool','nonlinear_pool'),('transfer135_pool','adaptive_regime_pool'),('blend135','adaptive_regime_pool')],136:[('kriging_pool','adaptive_regime_pool'),('kriging_p133_pool','adaptive_regime_pool'),('kriging_pool','nonlinear_pool')],137:[('hurdle_gate_pool','adaptive_regime_pool'),('hurdle_tail_pool','adaptive_regime_pool'),('hurdle_full_pool','adaptive_regime_pool'),('hurdle_p133_pool','adaptive_regime_pool'),('hurdle_full_pool','nonlinear_pool')]}
pilot='--pilot' in sys.argv
for stage in map(int,[x for x in sys.argv[1:] if x!='--pilot']):
    D=R/f'p{stage}_work';O=R/f'deliverables/P{stage}'
    r=pd.concat([pd.read_csv(p) for p in ([D/'group_1.csv',D/'group_3.csv'] if pilot else sorted(D.glob('group_*.csv')))],ignore_index=True);assert r.idx.is_unique
    d=core.d.iloc[r.idx];assert np.array_equal(r.id,d.id) and np.allclose(r.y,d.discount)
    r['priority']=(d.price_firm.eq(0)&d.km.notna()).to_numpy()
    r.to_csv(O/f'P{stage}_{"PILOT_" if pilot else ""}OOF.csv',index=False)
    rows=[]
    for scope,z in [('pooled',r),*list(r.groupby('fold')),('priority',r[r.priority]),('other',r[~r.priority])]:
        for k,c in CONFIG[stage]:
            g=abs(z.y-z[c])-abs(z.y-z[k]);lo,hi=core.ci(z,g)
            rows.append(dict(scope=scope,model=k,control=c,n=len(z),mae=abs(z.y-z[k]).mean(),control_mae=abs(z.y-z[c]).mean(),gain=g.mean(),ci_lo=lo,ci_hi=hi))
    a=pd.DataFrame(rows);a.to_csv(O/f'P{stage}_{"PILOT_" if pilot else ""}RESULTS.csv',index=False);print(stage,a[a.scope.isin(['pooled','priority'])].to_string(index=False))
