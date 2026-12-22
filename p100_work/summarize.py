import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];W=ROOT/'p100_work';O=ROOT/'deliverables/P100'
from evaluate import load,masks,bootstrap,search
import numpy as np,pandas as pd
x,fams=load();p=x.P99.to_numpy();y=x.y.to_numpy();m=masks(x)
sel=json.loads((O/'selection.json').read_text());preds={}
for name,k in [('P100','rules'),('P100_aggressive','aggressive_rules')]:
    pred=p.copy()
    for g,c,w in sel[k]:pred+=m[g]*w*(x[c].to_numpy()-p)
    preds[name]=np.maximum(0,pred)
    x[name]=preds[name]
models=['T4','P96','P97','P98','P99','P100','P100_aggressive']
b=abs(y-p);res=[];folds=[];segments=[]
for c in models:
    e=abs(y-x[c].to_numpy());g=b-e;gs=pd.Series(g).groupby(x.seed).mean();fs=pd.Series(g).groupby([x.seed,x.fold]).mean()
    lo,hi=bootstrap(x,g) if c!='P99' else (0,0)
    a=pd.Series(e).groupby(x.seed).mean()
    res.append([c,*a.tolist(),e.mean(),g.mean(),sum(fs>0),lo,hi])
    for (s,f),v in pd.Series(e).groupby([x.seed,x.fold]).mean().items():folds.append([c,s,f,v,fs.loc[(s,f)]])
    for name,ma in m.items():segments.append([c,name,int(ma.sum()/2),e[ma].mean(),g[ma].mean()])
R=pd.DataFrame(res,columns=['model','seed_84471613','seed_84471614','mae','gain_vs_P99','wins_vs_P99','bootstrap_lo','bootstrap_hi'])
R.to_csv(O/'P100_RESULTS.csv',index=False)
pd.DataFrame(folds,columns=['model','seed','fold','mae','gain_vs_P99']).to_csv(O/'P100_fold_results.csv',index=False)
pd.DataFrame(segments,columns=['model','segment','n_unique','mae','gain_vs_P99']).to_csv(O/'P100_segments.csv',index=False)
for s,t in x.groupby('seed'):
    cols=['idx','id','fold','y',*models,*sorted(set(c for _,c,_ in sel['rules']+sel['aggressive_rules']))]
    v=t[cols].sort_values('idx');assert np.array_equal(v.idx,np.arange(5000));v.to_csv(O/f'oof_{s}.csv',index=False)
r=search(x,fams);r.to_csv(W/'route_search.csv',index=False)
r['family']=r.expert.str.split('::').str[0]
# best simple global blend (not all families appropriate globally)
r.query("segment=='global'").sort_values('gain',ascending=False).groupby('family').head(1).to_csv(O/'P100_family_results.csv',index=False)
print(R.to_string(index=False),flush=True)
print(pd.read_csv(O/'P100_segments.csv').query("model in ['P99','P100']").to_string(index=False))
print('families',fams,'n_variants',len([c for c in x if c.split('::')[0] in fams and '::' in c]))
