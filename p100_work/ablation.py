"""Ablation of new pressure features and optimization convergence extension."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'p99_work'))
from structural import *
from calibrate_hedonic import get_hed,compact
from residual import smooth_lad,ordinal,proxies
def run(job):
    s,f=job;d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages');it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d)
    tr,q=d.iloc[it],d.iloc[iv];H,Hq=get_hed(s,f,it,iv)
    z=np.load(ROOT/f'p97_work/refpred_v2_calibrated_{s}_{f}.npz');assert np.array_equal(z['idx'],it);r={k:z[k] for k in z.files if k!='idx'}
    b=pd.read_csv(ROOT/f'deliverables/P99/oof_{s}.csv').set_index('idx').loc[iv];assert np.array_equal(q.id,b.id)
    E,Eq=compact(H,M),compact(Hq,Mq);A=np.c_[C[:,:37],M,E];B=np.c_[D[:,:37],Mq,Eq]
    y=tr.discount.to_numpy();pr=proxies(r,tr,p)['proxy'];P99=b.P99.to_numpy()
    out={'compact_lad_relative_no_anomalies':smooth_lad(A,y,pr,B,P99,'relative',.10,1.),
         'compact_ord_tail_no_anomalies':ordinal(A,y,pr,B,P99,'tail',1.)}
    pd.DataFrame(dict(idx=iv,fold=f,y=q.discount.to_numpy(),P99=P99,**out)).to_csv(ROOT/f'p100_work/ablation_{s}_{f}.csv',index=False)
    print(s,f,flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=5) as ex:list(ex.map(run,[(s,f) for s in SEEDS for f in range(1,6)]))
