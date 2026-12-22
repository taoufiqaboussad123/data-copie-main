from evaluate import *
import json,hashlib
OUT=ROOT/'deliverables/P99'
x=load();p=x.P98.to_numpy();y=x.y.to_numpy();base=abs(y-p);m=masks(x);m['except_private_flex_missing']=~m['private_flex_missing']
rules=json.loads((OUT/'selection.json').read_text())['rules'];pred=p.copy();weight=np.zeros(len(p))
for seg,col,w in rules:
    pred+=np.where(m[seg],w*(x[col]-p),0);weight+=w*m[seg]
assert weight.max()<=1
x['P99']=np.maximum(0,pred);gain=base-abs(y-x.P99)
a=[]
for s in SEEDS:
    z=pd.read_csv(ROOT/f'deliverables/P98/oof_{s}.csv').set_index('idx').loc[x.loc[x.seed==s,'idx']]
    assert np.array_equal(z.id,x.loc[x.seed==s,'id'])
    a.append(z)
ref=pd.concat(a)
for k in ['T4','P96','P97']:x[k]=ref[k].to_numpy()
models=['T4','P96','P97','P98','P99'];rows=[];folds=[];segs=[]
for k in models:
    v=x[k].to_numpy();loss=abs(y-v);g=base-loss;gg=pd.Series(g).groupby([x.seed,x.fold]).mean()
    ss=pd.Series(loss).groupby(x.seed).mean();lo,hi=bootstrap(x,g) if k=='P99' else (None,None)
    rows.append(dict(model=k,mae=loss.mean(),seed1=ss.iloc[0],seed2=ss.iloc[1],gain_vs_P98=g.mean(),fold_wins=int(sum(gg>0)),bootstrap_low=lo,bootstrap_high=hi))
    for (s,f),q in x.groupby(['seed','fold']):folds.append(dict(model=k,seed=s,fold=f,mae=abs(q.y-q[k]).mean(),gain_vs_P98=(abs(q.y-q.P98)-abs(q.y-q[k])).mean()))
    for seg,b in m.items():
        if seg=='except_private_flex_missing':continue
        segs.append(dict(model=k,segment=seg,n_unique=b.sum()//2,mae=loss[b].mean(),gain_vs_P98=g[b].mean()))
pd.DataFrame(rows).to_csv(OUT/'P99_RESULTS.csv',index=False);pd.DataFrame(folds).to_csv(OUT/'P99_fold_results.csv',index=False);pd.DataFrame(segs).to_csv(OUT/'P99_segments.csv',index=False)
for s,a in x.groupby('seed'):
    cols=['idx','id','fold','y','T4','P96','P97','P98','P99']+[k for seg,k,w in rules]
    a=a.sort_values('idx');assert np.array_equal(a.idx,np.arange(5000));a[cols].to_csv(OUT/f'oof_{s}.csv',index=False)
# exact delta from each component in isolation (the full prediction is a sum of disjoint
# and overlapping convex corrections; individual improvements cannot add exactly)
rr=[]
for seg,k,w in rules:
    v=p+np.where(m[seg],w*(x[k]-p),0);g=base-abs(y-v);q=pd.Series(g).groupby([x.seed,x.fold]).mean()
    rr.append(dict(expert=k,segment=seg,weight=w,mae=abs(y-v).mean(),gain_vs_P98=g.mean(),wins=int((q>0).sum())))
pd.DataFrame(rr).to_csv(OUT/'P99_components.csv',index=False)
# Summary of all families: best global fixed mixture and best routed expert - exploratory.
rrr=pd.read_csv(W/'route_search.csv');rrr['family']=rrr.expert.str.split('::').str[0]
families=[]
for fam,z in rrr.groupby('family'):
    g=z[z.segment=='global'].sort_values('mae').iloc[0]
    r=z.sort_values('mae').iloc[0]
    families.append(dict(family=fam,num_experts=z.expert.nunique(),best_global_mae=g.mae,best_global_expert=g.expert,best_global_weight=g.weight,best_global_wins=g.wins,best_routed_mae=r.mae,best_routed_expert=r.expert,best_routed_segment=r.segment,best_routed_weight=r.weight,best_routed_wins=r.wins))
pd.DataFrame(families).to_csv(OUT/'P99_family_results.csv',index=False)
# Price-only controls, not discount score.
price=[]
for s in SEEDS:
    for f in range(1,6):
        z=np.load(W/f'hedonic_{s}_{f}_4.npz');H=z['H'];M=np.load(ROOT/f'p96_work/market_{s}_{f}_4.npz')['M']
        price.append(dict(seed=s,fold=f,old_log_price_mae=abs(M[:,0]).mean(),new_consensus_log_price_mae=abs(np.median(H[:,:36:4],axis=1)).mean(),new_krr_alpha04_log_price_mae=abs(H[:,8]).mean()))
pd.DataFrame(price).to_csv(OUT/'P99_price_accuracy.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False));print(pd.DataFrame(segs).query("model=='P99'").to_string(index=False));print(pd.DataFrame(rr).to_string(index=False));print(pd.DataFrame(families).to_string(index=False))
