"""Aligned repeated group OOF; no test feedback. All candidate selection exploratory."""
import numpy as np,pandas as pd
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'deliverables/P103'
SEEDS=[84471613,84471614]
d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
def masks(q):
    f=q.price_firm.eq(1).to_numpy();p=q.seller_type.eq('private').to_numpy();m=q.km.isna().to_numpy();old=(2019-q.reg_year>=12).to_numpy()
    return {'global':np.ones(len(q),bool),'firm':f,'dealer_flex':~f&~p,'private_flex_known':~f&p&~m,'private_flex_missing':~f&p&m,'old_km_known':old&~m,'hard':old|m,'km_missing':m,'old_private_known':old&~m&p&~f,'old_dealer_known':old&~m&~p&~f}
def load():
    x=pd.concat([pd.read_csv(ROOT/f'deliverables/P102/oof_plus_{s}.csv').assign(seed=s) for s in SEEDS]).sort_values(['seed','idx']).reset_index(drop=True)
    assert len(x)==10000 and all(x.groupby('seed').idx.nunique()==5000)
    assert np.array_equal(x.id,d.iloc[x.idx].id) and np.allclose(x.y,d.iloc[x.idx].discount)
    for fam in ['forest','graph','manifold','varying','nested']:
        a=pd.concat([pd.read_csv(ROOT/f'p103_work/{fam}_{s}_{f}.csv').assign(seed=s) for s in SEEDS for f in range(1,6)]).sort_values(['seed','idx']).reset_index(drop=True)
        assert np.array_equal(a[['seed','idx','fold']].values,x[['seed','idx','fold']].values)
        assert np.allclose(a[['y','P100']],x[['y','P100']],rtol=0,atol=1e-9)
        for c in a.columns.difference(['seed','idx','fold','y','P100']):x[f'{fam}::{c}']=a[c].to_numpy()
    assert np.isfinite(x.select_dtypes('number')).all().all()
    return x
def score(x,p,base):
    g=np.abs(x.y-x[base])-np.abs(x.y-p); wins=(g.groupby([x.seed,x.fold]).mean()>0).sum()
    return [float(np.abs(x.y-p).mean()),float(g.mean()),int(wins),*g.groupby(x.seed).mean().tolist()]
def boot(x,p,base):
    g=pd.DataFrame({'idx':x.idx,'gain':np.abs(x.y-x[base])-np.abs(x.y-p)}).groupby('idx').gain.mean()
    v=pd.DataFrame({'seller':d.iloc[g.index].seller_id.to_numpy(),'gain':g.values}).groupby('seller').gain.agg(['sum','size'])
    rng=np.random.default_rng(103);vals=v[['sum','size']].to_numpy()
    sim=[]
    for _ in range(5000):
        k=rng.integers(len(v),size=len(v));sim.append(vals[k,0].sum()/vals[k,1].sum())
    return np.quantile(sim,[.025,.975])
def main():
    x=load();m=masks(d.iloc[x.idx]);res=[]
    for c in [c for c in x if '::' in c]:
        for seg,mask in m.items():
            for w in [.1,.2,.3,.5,1.]:
                for base in ['P100','P102_plus']:
                    p=x[base]+w*mask*(x[c]-x[base])
                    res.append([base,*c.split('::'),seg,w,int(mask.sum()/2),*score(x,p,base)])
    a=pd.DataFrame(res,columns=['base','family','expert','segment','weight','n_unique','mae','gain','wins','seed1','seed2'])
    a.to_csv(OUT/'P103_all_results.csv',index=False)
    for base in ['P100','P102_plus']:
        for fam in ['forest','graph','manifold','varying','nested']:
            r=a[(a.base==base)&(a.family==fam)].sort_values('gain',ascending=False)
            print(base,fam,r.head(5).to_string(index=False),sep='\n')
    print('raw pool/gates', sorted([(float(np.abs(x.y-x[c]).mean()),c) for c in x if c.startswith('nested::') and not c.endswith('_transfer')]))
    # Fixed graph hypotheses, avoid extrapolating weights.
    rr=[]
    Cand={}
    for v in ['inductive_lad_relative','transductive_lad_relative']:
        for w in [.3,.5]:
            for segs in [('private_flex_known',),('private_flex_known','dealer_flex')]:
                for mode in ['convex','add']:
                    name=f'{v}__{w}__{"+".join(segs)}__{mode}'
                    mask=np.logical_or.reduce([m[s] for s in segs]);p=x.P102_plus+w*mask*(x['graph::'+v]-x['P102_plus' if mode=='convex' else 'P100']);Cand[name]=np.maximum(0,p)
    for name,p in Cand.items():
        rr.append([name,*score(x,p,'P102_plus'),*score(x,p,'P100'),*boot(x,p,'P102_plus'),*boot(x,p,'P100')])
    r=pd.DataFrame(rr,columns=['name','mae','gain_vs_plus','wins_plus','plus_seed1','plus_seed2','mae2','gain_vs_p100','wins_p100','p100_seed1','p100_seed2','ci_plus_low','ci_plus_high','ci_p100_low','ci_p100_high']).drop(columns='mae2')
    r.to_csv(OUT/'P103_graph_combinations.csv',index=False)
    print(r.sort_values('mae').to_string(index=False))
if __name__=='__main__':main()
