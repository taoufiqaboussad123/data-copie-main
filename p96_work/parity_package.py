import sys,os
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'deliverables/P96'))
from market_models import *
from p92_advanced_spatial_hurdle import bootstrap
s,f=84471613,1
d=pd.read_csv(R/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
A=[np.load(R/f'p95_work/features_{s}_{f}_{j}.npz') for j in range(5)]
B=[np.load(R/f'p96_work/market_{s}_{f}_{j}.npz') for j in range(5)]
for a,b in zip(A,B):
 for k in ('it','iv'):assert np.array_equal(a[k],b[k])
ii=np.concatenate([a['iv'] for a in A[:4]]);order=np.argsort(ii)
it=ii[order];iv=A[4]['iv'];C=np.concatenate([a['C'] for a in A[:4]])[order];p=np.concatenate([a['p'] for a in A[:4]])[order];M=np.concatenate([b['M'] for b in B[:4]])[order]
a=pd.read_csv(R/f'deliverables/P96/oof_{s}.csv').set_index('idx').loc[iv];q=d.iloc[iv]
pred,*_=final_predict(C,d.discount.iloc[it].to_numpy(),p,A[4]['C'],A[4]['p'],a.T4.to_numpy(),a.P94.to_numpy(),a.P95.to_numpy(),M,B[4]['M'],q.km.isna().to_numpy())
err=float(np.max(np.abs(pred-a.P96)))
print('Package selected prediction parity, cached fold 1',err)
assert err<1e-7
