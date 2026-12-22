"""Replay the frozen coefficients without fitting, including all market exclusions."""
from .nested import ROOT,OUT,CPU,sha,data
from .fit import make_refs
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import json

def main():
    manifest=json.loads((OUT/'manifest.json').read_text())
    for path,digest in manifest['sha256'].items():assert sha(ROOT/path)==digest,path
    fit=json.loads((OUT/'fit.json').read_text())
    d,it,iv,splits=data()
    cov=d.drop(columns=['discount','id'])
    with np.load(OUT/'predictions.npz') as p:z=dict(p)
    with np.load(ROOT/'research/campagne_p45/oof_aligned.npz') as p:
        assert np.array_equal(z['T0'],p['adaptive'][iv])
    frames=[]
    for j,(a,b) in enumerate(splits,1):
        with np.load(OUT/f'inner_{j}.npz') as p:
            assert np.array_equal(a,p['fit']) and np.array_equal(b,p['cal'])
            assert not np.intersect1d(iv,np.r_[a,b]).size
            frames.append(make_refs(cov,a,b,p['base'],j))
    g=pd.concat(frames).sort_index()
    assert np.array_equal(g.index,it)
    q=make_refs(cov,it,iv,z['T0'],0)
    assert np.array_equal(q['rank'].notna(),z['eligible']) and np.array_equal(q.r3.notna(),z['common'])
    assert np.array_equal(z['common'],z['eligible']&(q.away>=q.m+10))
    yy=d.discount.to_numpy()[iv]
    assert np.all(~z['eligible']|((d.price_firm.to_numpy()[iv]==0)&d.km.notna().to_numpy()[iv]))
    for key,item in fit['models'].items():
        field='r3' if key.endswith('_matched') or key=='T3' else 'rank'
        h=g.loc[g[field].notna()]
        X=h[item['features']].to_numpy()
        mu,sd=X.mean(0),X.std(0)
        assert np.allclose(mu,item['mean']) and np.allclose(sd,item['sd'])
        beta=np.array(item['beta'])
        residual=d.discount.loc[h.index].to_numpy()-h.base.to_numpy()-beta[0]-((X-mu)/sd)@beta[1:]
        obj=abs(residual).mean()+.01*sum(beta[1:]**2)
        assert abs(obj-item['certificate']['primal'])<1e-10 and item['certificate']['gap']<1e-6
        mask=q[field].notna().to_numpy()
        pred=z['T0'].copy()
        shift=beta[0]+((q.loc[mask,item['features']].to_numpy()-mu)/sd)@beta[1:]
        pred[mask]=np.clip(pred[mask]+np.clip(shift,-2,2),0,100)
        assert np.allclose(pred,z[key],atol=1e-12,rtol=0)
    scores=pd.read_csv(OUT/'scores.csv')
    for label,flag,suffix in [('principal','eligible',''),('commun','common','_matched')]:
        for segment,mask in [('global',np.ones(len(iv),bool)),('couvert',z[flag]),('non_couvert',~z[flag])]:
            row=scores[(scores.cohorte==label)&(scores.segment==segment)].iloc[0]
            for name in ['T0','T1','T2','T3']:
                key=name+suffix if name in ('T1','T2') else name
                assert abs(np.mean(abs(yy[mask]-z[key][mask]))-row[name])<1e-9
    print('PASS',len(manifest['sha256']),'hashes, 4000 internal and 1000 external positions, frozen predictions and scores')
if __name__=='__main__':
    with threadpool_limits(1):main()
