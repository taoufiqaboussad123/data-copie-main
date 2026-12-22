"""Contrôle des masses et frontières à partir des sorties P57, sans entraînement."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from research.campagne_p57.analyze import auc, bootstrap, conditional

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
d=pd.read_csv(ROOT/'data/train.csv',usecols=['id','discount','seller_id','price_firm','reg_year','km'])
target=(d.price_firm.eq(0)&d.reg_year.le(2011)&d.km.isna()).to_numpy()
result={}
with np.load(ROOT/'research/campagne_p57/oof_aligned.npz',allow_pickle=False) as z:
    assert np.array_equal(z['id'],d.id.to_numpy(dtype=str))
    for protocol in ('random','group'):
        b=z[protocol+'_base']; sign=z[protocol+'_sign']; p=z[protocol+'_gbm']; fold=z[protocol+'_fold']
        assert (fold>0).all()
        result[protocol]={}
        y=d.discount.to_numpy(float)
        masks={'b_positive':b>1e-6,'b_above_03':b>.3,'b_above_03_without_y_atoms':(b>.3)&(y!=0)&(~np.isclose(y,.3,atol=1e-10))}
        for segment,sub in [('all',np.ones(len(d),bool)),('target',target)]:
            for name,mask in masks.items():
                m=mask&sub; cy,cp,keep=conditional(sign[m],p[m]); sellers=d.seller_id.to_numpy()[m][keep]
                result[protocol][segment+'_'+name]={'n':int(m.sum()),'nonzero_n':len(cy),
                    'auc':auc(cy,cp),'ci95':bootstrap(cy,cp,sellers),
                    'fold_auc':[auc(*conditional(sign[m&(fold==j)],p[m&(fold==j)])[:2]) for j in range(1,6)]}
(OUT/'frontieres.json').write_text(json.dumps(result,indent=2),encoding='utf8')
