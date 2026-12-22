from pathlib import Path
import numpy as np,pandas as pd
from scipy.spatial.distance import cdist
R=Path(__file__).resolve().parents[1];D=R/'p140_work';O=R/'deliverables/P140'
d=pd.read_csv(R/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
bins=np.array([0.,.004,.008,.015,.025,.05,.1,.2])
def run(o,model,protocol,seed):
    rows=[]
    for fold,z in o.groupby('fold'):
        q=d.iloc[z.idx.to_numpy()].reset_index(drop=True)
        assert np.array_equal(q.id,z.id) and np.allclose(q.discount,z.y)
        m=(q.price_firm.eq(0)&q.km.notna()).to_numpy()
        q=q.iloc[np.flatnonzero(m)].reset_index(drop=True);y=np.clip((z.y-z[model]).to_numpy()[m],-12,12);y=(y-y.mean())/max(y.std(),1e-8)
        for city in sorted(q.city.unique()):
            i=np.flatnonzero(q.city.eq(city));t=q.iloc[i];g=cdist(t[['lat','lon']],t[['lat','lon']]);diff=np.triu(t.seller_id.to_numpy()[:,None]!=t.seller_id.to_numpy()[None,:],1)
            prod=y[i,None]*y[i][None,:]
            for a,b in zip(bins[:-1],bins[1:]):
                ix=diff&(g>=a)&(g<b);rows.append(dict(protocol=protocol,seed=seed,model=model,fold=fold,city=city,lo=a,hi=b,n=int(ix.sum()),ps=float(prod[ix].sum())))
    return rows
rows=[]
for s in (84471613,84471614):
    o=pd.read_csv(R/f'deliverables/P104/oof_P104_{s}.csv');rows+=run(o,'P103T_P104','historical',s)
o=pd.read_csv(R/'deliverables/P133/P133_OOF.csv')
for m in ['nonlinear_pool','adaptive_regime_pool']:rows+=run(o,m,'group',106)
a=pd.DataFrame(rows);a.to_csv(O/'P140_PAIR_DETAILS.csv',index=False);z=a.groupby(['protocol','model','lo','hi'],as_index=False)[['n','ps']].sum();z['normalized_pair_product']=z.ps/z.n
z.to_csv(O/'P140_RESULTS.csv',index=False);print(z.to_string(index=False))
# Repeated historical OOF, average absolute error per announcement before aggregating.
p=pd.concat([pd.read_csv(R/f'deliverables/P104/oof_P104_{seed}.csv')[['idx','y','P103T_P104']] for seed in [84471613,84471614]])
p['error']=abs(p.y-p.P103T_P104)
p=p.groupby('idx').agg(y=('y','first'),error=('error','mean')).sort_index()
assert np.allclose(p.y,d.discount)
p['regime']=np.where(d.price_firm.eq(1),'firm',np.where(d.km.isna(),np.where(d.seller_type.eq('private'),'private_flex_missing','dealer_flex_missing'),np.where(d.seller_type.eq('private'),'private_flex_known','dealer_flex_known')))
z=p.groupby('regime').error.agg(n='size',mae='mean',total='sum').sort_values('total',ascending=False);z['global_contribution']=z.total/len(d);z['fraction_total_loss']=z.total/z.total.sum()
z.to_csv(O/'P140_ERROR_BUDGET.csv');print(z.to_string())
