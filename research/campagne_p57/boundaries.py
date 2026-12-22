"""Contrôle descriptif des effets de frontière, après analyse principale."""
import json
import numpy as np
import pandas as pd
from .analyze import OUT, ROOT, auc, conditional, bootstrap

d=pd.read_csv(ROOT/'data/train.csv',usecols=lambda c:c!='n_messages')
target=(d.price_firm.eq(0)&d.reg_year.le(2011)&d.km.isna()).to_numpy()
result={}
for protocol in ('random','group'):
    ix=[]; b=[]; y=[]; probs={'logistic':[],'gbm':[]}; fold=[]
    for j in range(1,6):
        path=OUT/f'{protocol}_{j}.npz'
        if not path.exists(): continue
        with np.load(path,allow_pickle=False) as z:
            ix.extend(z['idx']); b.extend(z['base']); y.extend(z['sign']); fold.extend([j]*len(z['idx']))
            for k in probs: probs[k].extend(z[k])
    ix=np.array(ix); b=np.array(b); y=np.array(y); fold=np.array(fold)
    if not len(ix): continue
    result[protocol]={}
    for name,m in [('all',np.ones(len(ix),bool)),('target',target[ix]),
                   ('negotiable_interior',d.price_firm.to_numpy()[ix].__eq__(0)&(b>1e-6)&(b<100-1e-6)),
                   ('target_interior',target[ix]&(b>1e-6)&(b<100-1e-6))]:
        rec={'n':int(m.sum()),'baseline_zero':int((m&(abs(b)<=1e-6)).sum()),
             'sign_counts':np.bincount(y[m],minlength=3).tolist(),'models':{}}
        for k,p in probs.items():
            cy,cp,keep=conditional(y[m],np.array(p)[m]); sellers=d.seller_id.to_numpy()[ix][m][keep]
            rec['models'][k]={'auc':auc(cy,cp),'ci95':bootstrap(cy,cp,sellers)}
        result[protocol][name]=rec
(OUT/'boundaries.json').write_text(json.dumps(result,indent=2),encoding='utf8')
