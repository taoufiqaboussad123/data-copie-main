"""Repeat selected modulated field with more optimization iterations."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'p99_work'))
from structural import *
from modulated import fit_field2,CONFIGS
from tobit import matrix
from hotspot import geom
from calibrate_hedonic import get_hed,compact
def experts(tr,q,C,D,M,Mq,N,Nq,G,Gq,H,Hq):
    y=tr.discount.to_numpy()
    _,_,A,B,AA,BB,*_=matrix(tr,q,C,D,M,Mq,N,Nq,G,Gq,'rich');X,V=positive_design(A,B)
    p0,_=gate(A,B,AA,BB,y,'log_0.12');z,_=gate(A,B,AA,BB,y,'hgb');p0=.65*p0+.35*z
    F,diag=fit_field2(X,V,y,tr,q,geom(tr,q),compact(H,M),compact(Hq,Mq),CONFIGS['field_four'],maxiter=2500)
    return median(np.column_stack([p0,p0[:,None]+(1-p0[:,None])*F])),diag
def run(job):
    import time,json
    s,f=job;t=time.time();d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages');it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv]
    N,Nq,_,_=get_transfer(s,f,it,iv);G,Gq=get_geo(s,f,it,iv);H,Hq=get_hed(s,f,it,iv)
    ref=pd.read_csv(ROOT/f'deliverables/P99/oof_{s}.csv').set_index('idx').loc[iv];assert np.array_equal(q.id,ref.id)
    out,diag=experts(tr,q,C,D,M,Mq,N,Nq,G,Gq,H,Hq)
    a=pd.DataFrame(dict(idx=iv,fold=f,y=q.discount.to_numpy(),P99=ref.P99.to_numpy(),field_four_2500=out))
    a.to_csv(ROOT/f'p100_work/converge2500_{s}_{f}.csv',index=False)
    print(s,f,round(time.time()-t,1),diag,flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as ex:list(ex.map(run,[(s,f) for s in SEEDS for f in range(1,6)]))
