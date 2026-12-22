import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];W=ROOT/'p100_work';O=ROOT/'deliverables/P100'
sys.path.insert(0,str(ROOT/'p99_work'))
def bootstrap(x,g):
    b=pd.DataFrame({'g':g,'idx':x.idx,'seller':x.seller_id}).groupby(['idx','seller']).g.mean().reset_index().groupby('seller').g.agg(['sum','count']).to_numpy()
    rng=np.random.default_rng(100);z=[]
    for _ in range(5000):
        a=b[rng.integers(0,len(b),len(b))].sum(0);z.append(a[0]/a[1])
    return np.quantile(z,[.025,.975])
import numpy as np,pandas as pd
SEEDS=[84471613,84471614]
def load(families=None):
    d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    fams=families or [fam for fam in ['spatial','inverse','pressure','modulated','fieldgate','ablation','converge','converge2500','hard'] if all((W/f'{fam}_{s}_{f}.csv').exists() for s in SEEDS for f in range(1,6))]
    rows=[]
    for s in SEEDS:
        for f in range(1,6):
            a=pd.read_csv(ROOT/f'deliverables/P99/oof_{s}.csv').query('fold==@f').sort_values('idx').reset_index(drop=True)
            for fam in fams:
                b=pd.read_csv(W/f'{fam}_{s}_{f}.csv').sort_values('idx').reset_index(drop=True)
                assert np.array_equal(a.idx,b.idx) and np.allclose(a.y,b.y) and np.allclose(a.P99,b.P99)
                a=pd.concat([a,pd.DataFrame({fam+'::'+k:b[k] for k in b if k not in ('idx','fold','y','P99')})],axis=1)
            q=d.iloc[a.idx];assert np.array_equal(q.id,a.id)
            a['old']=(2019-q.reg_year>=12).to_numpy();a['seed']=s;a['seller_id']=q.seller_id.to_numpy();a['firm']=q.price_firm.eq(1).to_numpy();a['private']=q.seller_type.eq('private').to_numpy();a['missing']=q.km.isna().to_numpy();rows.append(a)
    return pd.concat(rows,ignore_index=True),fams
def masks(x):
    f=x.firm.to_numpy();p=x.private.to_numpy();m=x.missing.to_numpy()
    return {'global':np.ones(len(x),bool),'firm':f,'dealer_flex':~f&~p,'private_flex_known':~f&p&~m,'private_flex_missing':~f&p&m,'hard':x.old.to_numpy()|m,'old_km_known':x.old.to_numpy()&~m,'km_missing':m}
def search(x,fams):
    p=x.P99.to_numpy();y=x.y.to_numpy();base=abs(y-p);rows=[]
    for c in [c for c in x if c.split('::')[0] in fams and '::' in c]:
        v=x[c].to_numpy()
        for k,mask in masks(x).items():
            for w in ([1.] if c.startswith('fieldgate::') else [.10,.15,.2,.3,.4,.5,.75,1.]):
                pred=np.where(mask,(1-w)*p+w*v,p);g=base-abs(y-pred);h=pd.Series(g).groupby([x.seed,x.fold]).mean();z=pd.Series(g).groupby(x.seed).mean()
                rows.append([c,k,w,abs(y-pred).mean(),g.mean(),g[mask].mean(),int(sum(h>0)),z.iloc[0],z.iloc[1]])
    return pd.DataFrame(rows,columns=['expert','segment','weight','mae','gain','segment_gain','wins','gain_seed1','gain_seed2'])
if __name__=='__main__':
    x,fams=load();r=search(x,fams);r.to_csv(W/'route_search.csv',index=False)
    print('families',fams,'base',abs(x.y-x.P99).mean(),flush=True)
    for k,a in r.groupby('segment'):
        print(k,a[(a.gain_seed1>0)&(a.gain_seed2>0)&(a.wins>=6)].nlargest(8,'gain').to_string(index=False),flush=True)
    print('best family-global',r.query("segment=='global'").assign(family=lambda a:a.expert.str.split('::').str[0]).sort_values('gain',ascending=False).groupby('family').head(1).to_string(index=False))
