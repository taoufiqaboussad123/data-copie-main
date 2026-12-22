"""Optional transductive ablation of temporal pressure. All official
train/test covariates may be used for comparator pool, only if permitted.
No external data, no query labels involved in feature construction."""
import os,sys,time
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for p0 in ['p99_work','p100_work','p101_work','p102_work','p103_work','p104_work']:sys.path.insert(0,str(ROOT/p0))
from structural import *
from risk_gate import base_features
from calibrate_hedonic import get_hed,compact
from residual import smooth_lad
from anchorcal import offset_fit
from temporal import features
from run import prox
def run(job):
    s,f=job;d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv]
    H,Hq=get_hed(s,f,it,iv);z=np.load(ROOT/f'p100_work/pressure_features_{s}_{f}.npz');F,Fq=z['F'],z['Fq']
    z=np.load(ROOT/f'p104_work/aligned_ref_{s}_{f}.npz');assert np.array_equal(z['it'],it);pr=z['p103']
    z=np.load(ROOT/f'p103_work/graph_features_{s}_{f}.npz');assert np.array_equal(z['it'],it);G,Gq=z['G'],z['Gq'];GT,GTq=z['A'],z['B']
    z=np.load(ROOT/f'p102_work/fingerprint_features_{s}_{f}.npz');assert np.array_equal(z['it'],it);A,B=z['A'],z['B']
    z=np.load(ROOT/f'p104_work/risk_ref_{s}_{f}.npz');E=z['E']
    ref=pd.read_csv(ROOT/f'deliverables/P104/oof_P104_{s}.csv').set_index('idx').loc[iv];assert np.array_equal(ref.id,q.id)
    X,V,U,W=base_features(tr,q,C,D,M,Mq,H,Hq,F,Fq,G,Gq,A,B);pr=prox(tr,U,pr,E)
    z=np.load(ROOT/'p105_work/time_all.npz');R,S=z['R'][it],z['R'][iv];y=tr.discount.to_numpy();pq=ref.P103T_P104.to_numpy()
    out={}
    for lab,x,v in [('samegraph',X,V),('transgraph',np.c_[X,GT],np.c_[V,GTq])]:
        for kind in ['relative','tail']:
            out['T_time_trans_'+lab+'_'+kind]=smooth_lad(np.c_[x,R],y,pr,np.c_[v,S],pq,kind,.10,1.)
        out['T_time_trans_'+lab+'_cdf']=offset_fit(np.c_[x,R],np.c_[v,S],C,D,y,pr,pq,'atom',.06,True)
    res=pd.DataFrame(dict(idx=iv,fold=f,id=q.id.to_numpy(),y=q.discount.to_numpy(),I=ref.P103_P104.to_numpy(),T=pq,**out))
    res.to_csv(ROOT/f'p105_work/trans_{s}_{f}.csv',index=False)
    print(s,f,sorted((float(abs(res.y-(pq+.3*(v-pq))).mean()),k) for k,v in out.items())[:2],flush=True)
if __name__=='__main__':
    path=ROOT/'p105_work/time_all.npz'
    if not path.exists():
        t=time.time();cols=lambda c:c not in ['discount','n_messages','id']
        a=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=cols);b=pd.read_csv(ROOT/'artifacts/data/test.csv',usecols=cols)
        both=pd.concat([a,b],ignore_index=True)
        R=features(both,both);np.savez_compressed(path,R=R[:len(a)],S=R[len(a):]);print('all',R.shape,time.time()-t,flush=True)
    jobs=[(s,f) for s in SEEDS for f in range(1,6) if not (ROOT/f'p105_work/trans_{s}_{f}.csv').exists()]
    with ProcessPoolExecutor(max_workers=3) as ex:list(ex.map(run,jobs))
