"""Matched atom-aware conditional PIT calibration of archived nested P103 CDFs."""
import os,sys
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'deliverables/P110'))
from p110_fresh_cdf import *
from concurrent.futures import ProcessPoolExecutor
CUT=np.array([0.,.3,.6,1.,1.5,2.,3.,4.,5.,6.,8.,10.,12.,15.,18.,22.,28.,36.,45.])
def level(F,p):
    p=np.broadcast_to(p,len(F))
    return np.array([0. if t<=r[0] else .3 if t<=r[1] else np.interp(t,r[1:],CUT[1:]) for t,r in zip(p,F)])
def ranks(F,y):
    right=np.array([np.interp(t,CUT,r) for t,r in zip(y,F)])
    left=right.copy();zero=y==0;atom=y==.3
    left[zero]=0;left[atom]=F[atom,0]
    return left,right
def pseudo(F):
    # Only observed coarse CDF summaries, not reconstructed P28 parameters.
    return dict(p0=F[:,0],pm=(F[:,1]-F[:,0])/np.maximum(1e-9,1-F[:,0]),q=np.column_stack([level(F,t) for t in [.05,.1,.2,.35,.5,.65,.8,.9,.95]]),amount=level(F,.5))
def job(s,f):
    d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    with np.load(ROOT/f'p103_work/nested_cdf_{s}_{f}.npz') as z:
        it,iv=z['it'],z['iv'];Fi=z['Fi'].mean(1);Fq=z['Fq'].mean(1)
    assert (np.diff(Fi,axis=1)>=-1e-9).all() and (np.diff(Fq,axis=1)>=-1e-9).all()
    with np.load(ROOT/f'artifacts/research/campagne_p83_quater_reprise/fold_{s}_{f}.npz') as z:
        assert np.array_equal(it,np.sort(z['train_idx'])) and np.array_equal(iv,z['idx'])
    tr,q=d.iloc[it],d.iloc[iv];yy=tr.discount.to_numpy();y=q.discount.to_numpy();base=level(Fq,.5)
    p=pd.read_csv(ROOT/f'p103_work/nested_{s}_{f}.csv').set_index('idx').loc[iv]
    assert np.allclose(p.y,y) and np.max(abs(base-p.raw_pool))<1e-8
    anchor=pd.read_csv(ROOT/f'deliverables/P104/oof_P104_{s}.csv').set_index('idx').loc[iv]
    assert np.array_equal(anchor.id,q.id) and np.allclose(anchor.y,y)
    p104=anchor.P103T_P104.to_numpy()
    A,B=contextual(tr,q,pseudo(Fi),pseudo(Fq))
    left,right=ranks(Fi,yy);wrong=left.copy();wrong[yy==.3]=right[yy==.3]
    m=(q.km.notna()&q.reg_year.le(2007))|(q.km.isna()&q.price_firm.eq(0))
    out={'raw_pool':base,'P104T':p104};meta={}
    for name,X,V in [('global',A[:,:1],B[:,:1]),('context',A,B)]:
        for method,l in [('correct',left),('wrong',wrong)]:
            a,b,info=calibrate(X,V,l,right)
            v=level(Fq,expit(-a/b));k=f'{name}_{method}'
            out[k]=v;out[k+'_transfer']=np.clip(p104+.3*(v-base)*m.to_numpy(),0,100)
            meta[k]=info
    r=pd.DataFrame(dict(idx=iv,id=q.id.to_numpy(),fold=f,seed=s,y=y,**out));r.to_csv(ROOT/f'p110_work/result_{s}_{f}.csv',index=False)
    atom=yy==.3;rpt=dict(n_atoms=int(atom.sum()),average_atom_width=float(np.mean((right-left)[atom])),fit=meta)
    (ROOT/f'p110_work/result_{s}_{f}.json').write_text(json.dumps(rpt,indent=2))
    print(s,f,{k:round(float(abs(y-v).mean()),6) for k,v in out.items()},flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as ex:
        fs=[ex.submit(job,s,f) for s in [84471613,84471614] for f in range(1,6)]
        for a in fs:a.result()
