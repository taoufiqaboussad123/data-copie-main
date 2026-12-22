"""Prepare final long-budget spatial and difficult-case experts on full train."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'p99_work'))
from p99_replay import test_arrays
from structural import *
from calibrate_hedonic import compact
from residual import proxies
from hard import local_lad
from converge2500 import experts
def main():
    tr,q,C,p,D,pv,M,Mq,N,Nq,G,Gq,H,Hq,T4,P98,r=test_arrays()
    base=pd.read_csv(ROOT/'deliverables/P99/P99_candidate_not_submitted.csv');assert base.id.equals(q.id);P99=base.discount.to_numpy()
    zz=np.load(ROOT/'p100_work/test_pressure_features.npz');F,Fq=zz['F'],zz['Fq']
    j=np.r_[np.arange(11),np.arange(11,N.shape[1],6),np.arange(12,N.shape[1],6),np.arange(13,N.shape[1],6)]
    E,Eq=compact(H,M),compact(Hq,Mq);A=np.c_[C,M,N[:,j],G,E,F];B=np.c_[D,Mq,Nq[:,j],Gq,Eq,Fq]
    out=local_lad(A,B,C,D,tr.discount.to_numpy(),proxies(r,tr,p)['proxy'],P99,tr,q,0.,'tail')
    print('hard done',flush=True)
    spatial,diag=experts(tr,q,C,D,M,Mq,N,Nq,G,Gq,H,Hq)
    print('spatial 2500',diag,flush=True)
    pd.DataFrame({'id':q.id,'converge2500::field_four_2500':spatial,'hard::rich_lad_0.0_tail':out}).to_csv(ROOT/'p100_work/test_extra_experts.csv',index=False)
if __name__=='__main__':main()
