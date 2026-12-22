from pathlib import Path
import sys
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'p114_work'))
from run import ci
import pandas as pd,numpy as np
D=R/'p116_work';O=R/'deliverables/P116'
paths=sorted(D.glob('group_*.csv'))
assert len(paths) in (2,5)
r=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True)
assert r.idx.is_unique and np.isfinite(r[['nonlinear','nonlinear_pool']]).all().all()
r.to_csv(O/'P116_OOF.csv',index=False)
rows=[]
for scope,z in [('pooled',r),*list(r.groupby('fold'))]:
    for m,c in [('nonlinear','fresh_context'),('nonlinear_pool','fresh_context_P106_pool')]:
        g=abs(z.y-z[c])-abs(z.y-z[m]);lo,hi=ci(z,g)
        rows.append(dict(scope=scope,model=m,control=c,n=len(z),mae=abs(z.y-z[m]).mean(),control_mae=abs(z.y-z[c]).mean(),gain=g.mean(),ci_lo=lo,ci_hi=hi))
a=pd.DataFrame(rows);a.to_csv(O/'P116_RESULTS.csv',index=False);print(a.to_string(index=False))
