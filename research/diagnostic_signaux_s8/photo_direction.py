"""Fixed photo-direction sensitivity, selected after exploratory sign screening.

No model is fit. Results are exploratory because the hypothesis was selected
using the same OOF data. Slopes are not optimized or proposed for submission.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent

def main():
    d=pd.read_csv(ROOT/'data/train.csv'); y=d.discount.to_numpy(float)
    with np.load(ROOT/'research/campagne_p21/p21a_fixed_oof.npz') as z:
        assert np.array_equal(z['idx'],np.arange(len(d)))
        p=z['A_D_50_50'].copy(); fold=z['fold'].copy()
    neg=d.price_firm.eq(0).to_numpy(); x=d.n_photos.to_numpy(float)
    centered=np.zeros(len(d))
    for f in np.unique(fold):
        tr=(fold!=f)&neg; va=(fold==f)&neg
        means=d.loc[tr].groupby('seller_type').n_photos.mean()
        centered[va]=x[va]-d.loc[va,'seller_type'].map(means).to_numpy()
    slopes=[-.3,-.1,.1]; gains=[]; rows=[]
    for slope in slopes:
        q=np.maximum(0,p+slope*centered); q[~neg]=0
        g=abs(y-p)-abs(y-q); gains.append(g)
        rows.append({'slope':slope,'mae':float(abs(y-q).mean()),'gain':float(g.mean()),
                     'fold_gains':[float(g[fold==f].mean()) for f in np.unique(fold)]})
    codes,sellers=pd.factorize(d.seller_id.astype(str)); ns=len(sellers)
    counts=np.bincount(codes,minlength=ns)
    sums=np.column_stack([np.bincount(codes,weights=g,minlength=ns) for g in gains])
    rng=np.random.default_rng(241219); boot=np.empty((3000,len(slopes)))
    for i in range(0,3000,100):
        ix=rng.integers(0,ns,size=(100,ns)); boot[i:i+100]=sums[ix].sum(1)/counts[ix].sum(1)[:,None]
    means=np.array([r['gain'] for r in rows]); se=boot.std(0,ddof=1)
    q=np.quantile(np.max(abs((boot-means)/np.where(se>0,se,1)),axis=1),.95)
    for j,row in enumerate(rows):row['simultaneous_ci95']=[float(means[j]-q*se[j]),float(means[j]+q*se[j])]
    result={'scope':'post-selection exploratory sensitivity, no independent confirmation',
            'baseline_mae':float(abs(y-p).mean()),'results':rows}
    (OUT/'photo_direction.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
