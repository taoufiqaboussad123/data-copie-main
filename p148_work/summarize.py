"""Verify predictions alignment and aggregate matched MAE with clustered bootstrap."""
from pathlib import Path
import pandas as pd,numpy as np
R=Path(__file__).resolve().parents[1]
d=pd.read_csv(R/'artifacts/data/train.csv',usecols=['id','seller_id','discount','km','price_firm','seller_type'])
models={
148: ['raw_pool','raw_transfer','raw_half','profile_pool','profile_transfer','profile_half'],
149: ['vector_pool','vector_transfer','vector_half','smooth_pool','smooth_transfer','smooth_half'],
150: ['gam_raw_alone','gam_raw_pool','gam_raw_mix','gam_add_alone','gam_add_pool','gam_add_transfer','gam_add_half','gam_interact_alone','gam_interact_pool','gam_interact_transfer','gam_interact_half']}
for n,M in models.items():
    w=R/f'p{n}_work';O=R/f'deliverables/P{n}';frames=[]
    for f in [1,3]:
        a=pd.read_csv(w/f'group_{f}.csv');q=d.iloc[a.idx.to_numpy()]
        assert np.array_equal(a.id,q.id) and np.array_equal(a.seller_id,q.seller_id) and np.allclose(a.y,q.discount)
        with np.load(w/f'cdf_{f}.npz') as z:
            assert np.array_equal(z['iv'],a.idx)
            for k in M:
                x=z[k];assert np.isfinite(x).all() and (np.diff(x,axis=1)>=-1e-6).all() and x.min()>=0 and x.max()<=1+1e-6
        a['firm']=q.price_firm.eq(1).to_numpy();a['missing_km']=q.km.isna().to_numpy();a['dealer']=q.seller_type.eq('dealer').to_numpy();frames.append(a)
    r=pd.concat(frames,ignore_index=True);assert r.idx.nunique()==len(r)
    r.to_csv(O/f'P{n}_OOF.csv',index=False)
    pairs=[(m,b) for m in M for b in ['adaptive_regime_pool','nonlinear_pool']]
    if n==148:pairs += [(f'profile_{k}',f'raw_{k}') for k in ['pool','transfer','half']]
    if n==149:pairs += [(f'smooth_{k}',f'vector_{k}') for k in ['pool','transfer','half']]
    if n==150:pairs += [(f'gam_interact_{k}',f'gam_add_{k}') for k in ['alone','pool','transfer','half']]
    rows=[]
    for s,z in [('pooled',r),*list(r.groupby('fold'))]:
        for seg,a in [('all',z),('firm',z[z.firm]),('known_flex',z[~z.firm&~z.missing_km]),('missing_flex',z[~z.firm&z.missing_km]),('private_known',z[~z.firm&~z.missing_km&~z.dealer]),('dealer_known',z[~z.firm&~z.missing_km&z.dealer])]:
            if len(a)<10:continue
            for m,b in pairs:
                l=abs(a.y-a[m]);cl=abs(a.y-a[b]);g=cl-l
                z0=a[['seller_id']].copy();z0['gain']=g;gp=z0.groupby('seller_id').gain.agg(['sum','size'])
                v=gp['sum'].to_numpy();c=gp['size'].to_numpy();rng=np.random.default_rng(148000);z1=[]
                for _ in range(50):
                    ix=rng.integers(0,len(v),(100,len(v)));z1.extend(v[ix].sum(1)/c[ix].sum(1))
                lo,hi=np.quantile(z1,[.025,.975])
                rows.append(dict(scope=s,segment=seg,model=m,control=b,n=len(a),mae=l.mean(),control_mae=cl.mean(),gain=g.mean(),ci_lo=lo,ci_hi=hi))
    z=pd.DataFrame(rows);z.to_csv(O/f'P{n}_RESULTS.csv',index=False)
    print(n,z[(z.scope=='pooled')&(z.segment=='all')&(z.control=='adaptive_regime_pool')][['model','mae','control_mae','gain','ci_lo','ci_hi']].to_string(index=False))
