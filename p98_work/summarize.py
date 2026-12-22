"""Summarize the fixed routes; conditional grouped bootstrap on paired errors."""
from evaluate import *
import json
OUT=ROOT/'deliverables/P98';OUT.mkdir(exist_ok=True)
x=load();d=pd.read_csv(ROOT/'artifacts/data/train.csv')
p=x.P97.to_numpy();y=x.y.to_numpy()
firm=x.firm.to_numpy();priv=x.private.to_numpy();miss=x.missing.to_numpy();m=~firm&priv&miss
# All comparisons use the unchanged, paired OOF rows.
t4=[];p96=[]
for s in [84471613,84471614]:
    a=pd.read_csv(ROOT/f'deliverables/P97/oof_{s}.csv').set_index('idx').loc[x.loc[x.seed==s,'idx']]
    assert np.allclose(a.P97,x.loc[x.seed==s,'P97'])
    t4.extend(a.T4);p96.extend(a.P96)
x['T4']=t4;x['P96']=p96
x['expert_residual']=x['proxy_tail_ord_1.0'];x['expert_missing']=x['geo_econ_ord_1.0'];x['expert_firm']=x['geo_atom_log']
def route(w,missing='geo_econ_ord_1.0',snap=True):
    v=p+.25*(x['proxy_tail_ord_1.0'].to_numpy()-p)+np.where(m,.25*(x[missing].to_numpy()-p),0)+np.where(firm,w*(x['geo_atom_log'].to_numpy()-p),0)
    return np.where(~firm&(v>.3)&(v<=1.25),.3,v) if snap else v
x['P98']=route(.15);x['P98_aggressive']=route(.4)
x['residual_only']=p+.25*(x['proxy_tail_ord_1.0'].to_numpy()-p)
x['transfer_only']=np.where(m,.75*p+.25*x['ord_reduced_1.0'],p)
x['P98_nofirm']=route(0,'ord_reduced_1.0')
x['P98_geo_nofirm']=route(0)
x['P98_no_snap']=route(.15,snap=False)
for s,a in x.groupby('seed'):
    a=a.sort_values('idx')
    assert len(a)==len(d) and np.array_equal(a.idx,np.arange(len(d))) and np.array_equal(a.id,d.id)
    a[['idx','id','fold','y','T4','P96','P97','expert_residual','expert_missing','expert_firm','P98','P98_aggressive']].to_csv(OUT/f'oof_{s}.csv',index=False)
g0=abs(y-p)
rng=np.random.default_rng(98)
def bootstrap(g):
    b=pd.DataFrame({'gain':g,'seller':x.seller_id,'idx':x.idx}).groupby(['idx','seller']).gain.mean().reset_index().groupby('seller').gain.agg(['sum','count']).to_numpy()
    rng=np.random.default_rng(98);z=[]
    for j in range(5000):
        a=b[rng.integers(0,len(b),len(b))].sum(0);z.append(a[0]/a[1])
    return np.quantile(z,[.025,.975]).tolist()
rows=[];folds=[];segments=[]
for k in ['T4','P96','P97','residual_only','transfer_only','P98_nofirm','P98_geo_nofirm','P98_no_snap','P98','P98_aggressive']:
    loss=abs(y-x[k].to_numpy());gain=g0-loss
    gg=pd.Series(gain).groupby([x.seed,x.fold]).mean()
    s1,s2=pd.Series(loss).groupby(x.seed).mean()
    low,high=bootstrap(gain) if k not in ('P97','T4','P96') else (None,None)
    rows.append(dict(model=k,mae_seed_84471613=s1,mae_seed_84471614=s2,mae=loss.mean(),gain_vs_P97=gain.mean(),fold_wins=int(sum(gg>0)),bootstrap_paired_seller_low=low,bootstrap_paired_seller_high=high))
    for (s,f),a in x.groupby(['seed','fold']):
        folds.append(dict(model=k,seed=s,fold=f,n=len(a),mae=abs(a.y-a[k]).mean(),gain_vs_P97=(abs(a.y-a.P97)-abs(a.y-a[k])).mean()))
    for name,mask in [('all',np.ones(len(x),bool)),('firm',firm),('dealer_flex',~priv&~firm),('private_flex_known',priv&~firm&~miss),('private_flex_missing',m),('all_missing',miss)]:
        segments.append(dict(model=k,segment=name,n_unique=int(mask.sum()/2),mae=loss[mask].mean(),gain_vs_P97=gain[mask].mean()))
a=pd.DataFrame(rows);a.to_csv(OUT/'P98_RESULTS.csv',index=False);pd.DataFrame(folds).to_csv(OUT/'P98_fold_results.csv',index=False);pd.DataFrame(segments).to_csv(OUT/'P98_segments.csv',index=False)
(OUT/'results.json').write_text(json.dumps(rows,indent=2))
print(a.to_string(index=False));print(pd.DataFrame(segments).query("model=='P98'").to_string(index=False))
