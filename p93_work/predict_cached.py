import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'deliverables/P93'))
from p93_run import arrays
from features import build
from pit_transport import transport
from specialist import expert
from calibration import predict
import p92_advanced_spatial_hurdle as old
import pandas as pd,numpy as np
root=ROOT/'artifacts';cache=ROOT/'p93_work'
D=pd.read_csv(root/'data/train.csv',usecols=lambda c:c!='n_messages')
q=pd.read_csv(root/'data/test.csv',usecols=lambda c:c!='n_messages')
z=np.load(root/'research/submission12/run1.npz',allow_pickle=False)
assert np.array_equal(q.id.to_numpy(str),z['id'])
p=z['T4'];t3=z['T3'];s11=z['S11'];local=z['local_level'];pit=z['pit_train']
assert np.allclose(p,.5*(t3+s11),rtol=0,atol=1e-10)
A,B,Q,R,W=build(D,q,p,t3,s11,local,pit)
print('test spatial/econ complete',flush=True)
tv=transport(D,q,p,t3,s11,local,pit)
print('test transport complete',flush=True)
sv=expert(D,q)
print('test expert complete',flush=True)
cand=[]
for seed in old.SEEDS:
 for f in range(1,6):
  idx,pt,X,S,E,L,V,t,s=arrays(root,D,seed,f,cache)
  y=D.discount.to_numpy()[idx]
  r=predict(X,S,E,L,V,t,s,y,pt,A,B,Q,R,W,tv,sv,p)
  cand.append(r['P93'])
  print('test calibration',seed,f,flush=True)
ans=np.clip(np.mean(cand,axis=0),0,100)
sample=pd.read_csv(root/'data/sample_submission.csv')
assert len(ans)==3000 and np.isfinite(ans).all() and sample.id.equals(q.id)
pd.DataFrame({'id':q.id,'discount':ans}).to_csv(ROOT/'deliverables/P93_candidate_not_submitted.csv',index=False)
print('Candidate generated',flush=True)
