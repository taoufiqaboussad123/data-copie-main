"""Diagnostics descriptifs de P12. Ne lit que le train et les prédictions archivées."""
from pathlib import Path
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parent
t=pd.read_csv(D.parents[1]/'data/train.csv')
def get(path,key):
    with np.load(D.parent/path) as z:
        assert np.array_equal(np.sort(z['idx']),np.arange(len(t)))
        return z[key][np.argsort(z['idx'])]
a=get('campagne_p9/lambda12_oof_predictions.npz','lambda1')
b=get('campagne_p10/rank2_full_oof_predictions.npz','rank2')
y=t.discount.to_numpy()
m=(a+b)/2
flex=t.price_firm.eq(0)
d=t.assign(p=m,err=y-m,loss=abs(y-m),high=y>=15,low=y<=.3,both=(y>a)&(y>b),above=y>m)
d['zone']=pd.cut(m,[-np.inf,8,15,np.inf],labels=['<=8','8_15','>15'])
d['photos']=pd.cut(t.n_photos,[-1,2,5,np.inf],labels=['0_2','3_5','6_plus'])
def summarize(frame,keys):
    return frame.groupby(keys,observed=True).agg(n=('id','size'),n_high=('high','sum'),n_both=('both','sum'),
        freq_high=('high','mean'),freq_low=('low','mean'),freq_above=('above','mean'),median_res=('err','median'),
        mae=('loss','mean'),sum_loss=('loss','sum')).reset_index()
pd.concat([summarize(d,['high']),summarize(d,['price_firm','zone']),
           summarize(d[flex],['zone','seller_type','photos'])],ignore_index=True).to_csv(D/'queue.csv',index=False)
rows=[]
for k in [0,1,5]:
    keep=~t.seller_id.isin(t.seller_id.value_counts().head(k).index)
    for w in [1,.75,.5,.25,0]:
        rows.append(dict(exclus=k,n=keep.sum(),poids_S5=w,mae=np.mean(abs(y-w*a-(1-w)*b)[keep])))
pd.DataFrame(rows).to_csv(D/'sensibilite.csv',index=False)
print(summarize(d,['price_firm','zone']).round(5).to_string(index=False))
print('Part des pertes sur Y >= 15',d.loc[d.high,'loss'].sum()/d.loss.sum())
