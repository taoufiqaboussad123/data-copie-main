from pathlib import Path
import sys,importlib.util
R=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('core',R/'p114_work/run.py');core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
import pandas as pd,numpy as np
configs={123:[('P123','nonlinear'),('P123_pool','nonlinear_pool'),('P123_route','nonlinear_pool')],124:[('kernel','nonlinear'),('kernel_market','kernel'),('kernel_pool','nonlinear_pool'),('kernel_market_pool','nonlinear_pool'),('kernel_market_route','nonlinear_pool')],125:[('neural','nonlinear'),('neural_market','neural'),('neural_pool','nonlinear_pool'),('neural_market_pool','nonlinear_pool')],126:[('categorical','nonlinear'),('categorical_tech','categorical'),('categorical_pool','nonlinear_pool'),('categorical_tech_pool','nonlinear_pool')],128:[('net_direct','raw_direct'),('net_pool','nonlinear_pool'),('raw_pool','nonlinear_pool')]}
for stage in map(int,sys.argv[1:]):
    D=R/f'p{stage}_work';O=R/f'deliverables/P{stage}'
    r=pd.concat([pd.read_csv(p) for p in sorted(D.glob('group_*.csv'))],ignore_index=True);assert r.idx.is_unique
    d=core.d.iloc[r.idx];assert np.array_equal(r.id,d.id) and np.allclose(r.y,d.discount)
    r['priority']=(d.price_firm.eq(0)&d.km.notna()).to_numpy()
    r.to_csv(O/f'P{stage}_OOF.csv',index=False)
    rows=[]
    for scope,z in [('pooled',r),*list(r.groupby('fold')),('priority',r[r.priority]),('other',r[~r.priority])]:
        for k,c in configs[stage]:
            g=abs(z.y-z[c])-abs(z.y-z[k]);lo,hi=core.ci(z,g)
            rows.append(dict(scope=scope,model=k,control=c,n=len(z),mae=abs(z.y-z[k]).mean(),control_mae=abs(z.y-z[c]).mean(),gain=g.mean(),ci_lo=lo,ci_hi=hi))
    a=pd.DataFrame(rows);a.to_csv(O/f'P{stage}_RESULTS.csv',index=False)
    print(stage,a[a.scope.isin(['pooled','priority'])].to_string(index=False))
