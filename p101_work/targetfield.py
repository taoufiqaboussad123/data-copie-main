"""Two targeted joint likelihood fields: professionals with negotiable price,
and older vehicles with reported km. All training references retained with
partial pooling (target segment weight 3)."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'p99_work'))
from structural import *
from jointfield import fit,design
from calibrate_hedonic import get_hed
CONFIGS={'dealer_focus':(4,.018,0.,'gauss','raw',3.,'dealer'),
         'old_focus':(4,.018,0.,'mixed','raw',3.,'old')}
def experts(tr,q,C,D,M,Mq,N,Nq,G,Gq,H,Hq,F,Fq,names=None,budget=950):
    Z=design(tr,q,C,D,M,Mq,N,Nq,G,Gq,H,Hq,F,Fq);out={};diag={}
    for k in (names or CONFIGS):
        p,c,diag[k]=fit(tr,q,Z,CONFIGS[k],budget)
        out[k]=median(np.column_stack([p,p[:,None]+(1-p[:,None])*c]))
    return out,diag
def run(job):
    import time,json
    s,f=job;t=time.time();d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv]
    N,Nq,_,_=get_transfer(s,f,it,iv);G,Gq=get_geo(s,f,it,iv);H,Hq=get_hed(s,f,it,iv)
    a=np.load(ROOT/f'p100_work/pressure_features_{s}_{f}.npz');assert np.array_equal(a['it'],it) and np.array_equal(a['iv'],iv);F,Fq=a['F'],a['Fq']
    ref=pd.read_csv(ROOT/f'deliverables/P100/oof_{s}.csv').set_index('idx').loc[iv];assert np.array_equal(ref.id,q.id)
    out,diag=experts(tr,q,C,D,M,Mq,N,Nq,G,Gq,H,Hq,F,Fq)
    res=pd.DataFrame(dict(idx=iv,fold=f,y=q.discount.to_numpy(),P100=ref.P100.to_numpy(),**out));res.to_csv(ROOT/f'p101_work/targetfield_{s}_{f}.csv',index=False);(ROOT/f'p101_work/targetfield_{s}_{f}.json').write_text(json.dumps(diag,indent=2))
    print(s,f,round(time.time()-t,1),sorted((abs(res.y-(.8*res.P100+.2*v)).mean(),k) for k,v in out.items()),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as ex:list(ex.map(run,[(s,f) for s in SEEDS for f in range(1,6)]))
