import numpy as np,pandas as pd
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];W=ROOT/'p99_work'
FAMILIES=['struct','hot','tobit','risk','select','gen','hedcal','geotobit','geofield']
SEEDS=[84471613,84471614]
def load(complete=True):
    d=pd.read_csv(ROOT/'artifacts/data/train.csv')
    fams=[fam for fam in FAMILIES if all((W/f'{fam}_{s}_{f}.csv').exists() for s in SEEDS for f in range(1,6))]
    print('completed',fams,flush=True)
    rows=[]
    for s in SEEDS:
        for f in range(1,6):
            r=pd.read_csv(ROOT/f'deliverables/P98/oof_{s}.csv').query('fold==@f').sort_values('idx')
            a=r[['idx','id','fold','y','P98']].reset_index(drop=True)
            for fam in fams:
                v=pd.read_csv(W/f'{fam}_{s}_{f}.csv').sort_values('idx').reset_index(drop=True)
                assert np.array_equal(a.idx,v.idx) and np.allclose(a.y,v.y) and np.allclose(a.P98,v.P98)
                z={fam+'::'+c:v[c] for c in v.columns if c not in ('idx','fold','y','P98','old_price_err','new_price_err') and not c.startswith(('low_','zero_','oracle_'))}
                a=pd.concat([a,pd.DataFrame(z)],axis=1)
            q=d.iloc[a.idx];assert np.array_equal(q.id,a.id)
            a['seed']=s;a['seller_id']=q.seller_id.to_numpy();a['firm']=q.price_firm.eq(1).to_numpy();a['private']=q.seller_type.eq('private').to_numpy();a['missing']=q.km.isna().to_numpy();rows.append(a)
    return pd.concat(rows,ignore_index=True)
def masks(x):
    f=x.firm.to_numpy();p=x.private.to_numpy();m=x.missing.to_numpy()
    return {'global':np.ones(len(x),bool),'firm':f,'dealer_flex':~f&~p,'private_flex_known':~f&p&~m,'private_flex_missing':~f&p&m}
def search(x):
    p=x.P98.to_numpy();y=x.y.to_numpy();base=abs(y-p);rows=[]
    for c in x.columns:
        if '::' not in c:continue
        v=x[c].to_numpy()
        for k,mask in masks(x).items():
            for w in [.10,.15,.25,.4,.5,.75,1.]:
                a=np.where(mask,(1-w)*p+w*v,p);g=base-abs(y-a);h=pd.Series(g).groupby([x.seed,x.fold]).mean();z=pd.Series(g).groupby(x.seed).mean()
                rows.append([c,k,w,abs(y-a).mean(),g.mean(),g[mask].mean(),int(sum(h>0)),z.iloc[0],z.iloc[1]])
    return pd.DataFrame(rows,columns=['expert','segment','weight','mae','gain','segment_gain','wins','gain_seed1','gain_seed2'])
def bootstrap(x,g):
    b=pd.DataFrame({'g':g,'idx':x.idx,'seller':x.seller_id}).groupby(['idx','seller']).g.mean().reset_index().groupby('seller').g.agg(['sum','count']).to_numpy()
    rng=np.random.default_rng(99);z=[]
    for _ in range(5000):
        a=b[rng.integers(0,len(b),len(b))].sum(0);z.append(a[0]/a[1])
    return np.quantile(z,[.025,.975])
if __name__=='__main__':
    x=load();r=search(x);r.to_csv(W/'route_search.csv',index=False)
    for k,a in r.groupby('segment'):
        print(k,a[(a.gain_seed1>0)&(a.gain_seed2>0)&(a.wins>=7)].nlargest(12,'gain').to_string(index=False))
