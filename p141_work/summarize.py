"""Check IDs and aggregate matched pilot errors, independent of model fitting."""
from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1]
data=pd.read_csv(R/'artifacts/data/train.csv',usecols=['id','discount','seller_id','price_firm','km','seller_type'])
def ci(z,g):
    a=z[['idx','seller_id']].copy();a['g']=np.asarray(g)
    a=a.groupby(['idx','seller_id'],as_index=False).g.mean().groupby('seller_id').g.agg(['sum','size'])
    v=a['sum'].to_numpy();n=a['size'].to_numpy();rng=np.random.default_rng(114000);out=[]
    for _ in range(50):
        i=rng.integers(0,len(a),(100,len(a)));out.extend(v[i].sum(1)/n[i].sum(1))
    return np.quantile(out,[.025,.975])
for num in [141,142,143,147]:
    w=R/f'p{num}_work';o=R/f'deliverables/P{num}';o.mkdir(exist_ok=True)
    frames=[]
    for f in sorted(w.glob('group_*.csv'))+sorted(w.glob('hist_*.csv')):
        a=pd.read_csv(f);q=data.iloc[a.idx.to_numpy()]
        assert np.array_equal(q.id,a.id) and np.array_equal(q.seller_id,a.seller_id) and np.allclose(q.discount,a.y)
        a['protocol']='group' if f.name.startswith('group') else 'hist';a['pilot']=f.stem
        mask=(q.price_firm.eq(0)&q.km.isna()).to_numpy()
        if 'missing_flex' in a:assert np.array_equal(a.missing_flex,mask)
        a['missing_flex']=mask;a['dealer']=q.seller_type.eq('dealer').to_numpy();a['firm']=q.price_firm.eq(1).to_numpy();frames.append(a)
    r=pd.concat(frames,ignore_index=True);r.to_csv(o/f'P{num}_OOF.csv',index=False)
    if num==141:
        c=['anchor','fusion_masked','fusion_point','fusion_marginal','fusion_low','fusion_high','fusion_native','standalone_masked','standalone_point','standalone_marginal','standalone_native','raw_masked','raw_point','raw_marginal','raw_low','raw_high','raw_native']
        pairs=[(k,'champion') for k in c]+[(k+'_route','champion') for k in c if k+'_route' in r]+[(k,'fusion_point') for k in ['fusion_marginal','fusion_masked']]+[('fusion_marginal','fusion_masked'),('standalone_marginal','standalone_point'),('raw_marginal','raw_point')]
    elif num==142:
        c=[k for k in r if k.startswith('ratio_')]
        pairs=[(k,'champion') for k in c]+[('ratio_'+p,p.removesuffix('_smooth_masked')+'_masked') for p in ['fusion_smooth_masked','standalone_smooth_masked']]+[('ratio_fusion_smooth_marginal','fusion_marginal'),('ratio_fusion_hgb_masked','fusion_masked')]
    elif num==143:
        pairs=[(k,'champion') for k in r if k.startswith('lad_')]+[(f'lad_latent_{v}',f'lad_p110_{v}') for v in [.5,1.]]
    else:
        pairs=[(k,b) for k in ['specialist_pool','specialist_blend','middle_band'] for b in ['adaptive_regime_pool','nonlinear_pool']]
    rows=[]
    for scope,z in [*list(r.groupby('protocol')),*list(r.groupby('pilot'))]:
        for seg,a in [('all',z),('missing_flex',z[z.missing_flex]),('missing_dealer',z[z.missing_flex&z.dealer]),('missing_private',z[z.missing_flex&~z.dealer]),('known_flex',z[~z.missing_flex&~z.firm]),('firm',z[z.firm])]:
            if len(a)<10:continue
            for m,b in pairs:
                if a[[m,b]].isna().any().any():continue
                loss=abs(a.y-a[m]);control=abs(a.y-a[b]);g=control-loss;l,h=ci(a,g)
                rows.append(dict(scope=scope,segment=seg,model=m,control=b,n=len(a),n_unique=a.idx.nunique(),mae=loss.mean(),control_mae=control.mean(),gain=g.mean(),ci_lo=l,ci_hi=h))
    z=pd.DataFrame(rows);z.to_csv(o/f'P{num}_RESULTS.csv',index=False)
    print(num,z.shape)
