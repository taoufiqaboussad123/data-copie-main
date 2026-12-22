import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'deliverables/P94'))
import numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
from p94_run import test_predict
from features import build
from pit_transport import transport
from specialist import expert
from spatial_fields import field
from p92_advanced_spatial_hurdle import SEEDS
def main():
    root=ROOT/'artifacts';cache=ROOT/'p93_work';out=ROOT/'p94_work'
    # Reuse only fold-aligned spatial fields from the exact implementation.
    for s in SEEDS:
        for f in range(1,6):
            src=out/f'geo_{s}_{f}.npz';dst=cache/src.name
            if not dst.exists():
                import shutil;shutil.copyfile(src,dst)
    d=pd.read_csv(root/'data/train.csv',usecols=lambda c:c!='n_messages')
    q=pd.read_csv(root/'data/test.csv',usecols=lambda c:c!='n_messages')
    with np.load(root/'research/submission12/run1.npz',allow_pickle=False) as z:
        assert np.array_equal(q.id.to_numpy(str),z['id']);p=z['T4'];assert np.allclose(p,.5*(z['T3']+z['S11']),rtol=0,atol=1e-10)
        query=(*build(d,q,p,z['T3'],z['S11'],z['local_level'],z['pit_train']),transport(d,q,p,z['T3'],z['S11'],z['local_level'],z['pit_train']),expert(d,q))
        print('P93 test features completed',flush=True)
        G,F=field(d,q,z['pit_train'])
        print('P94 test spatial fields completed',flush=True)
    jobs=[(root,cache,s,f,query,p,q.km.isna().to_numpy(),G,F,'P94') for s in SEEDS for f in range(1,6)]
    with ProcessPoolExecutor(max_workers=5) as ex:pr=list(ex.map(test_predict,jobs))
    ans=np.clip(np.mean(pr,axis=0),0,100);assert len(ans)==len(q) and np.isfinite(ans).all()
    sample=pd.read_csv(root/'data/sample_submission.csv');assert sample.id.equals(q.id) and list(sample)==['id','discount']
    pd.DataFrame({'id':q.id,'discount':ans}).to_csv(ROOT/'deliverables/P94_candidate_not_submitted.csv',index=False)
    print('Candidate generated. No Kaggle submission.')
if __name__=='__main__':main()
