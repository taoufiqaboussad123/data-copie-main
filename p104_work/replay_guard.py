"""Replays the P103 honest forest carry-over only in the unchanged missing-km
private-negotiable segment. Exploratory; not P104 breakthrough; no submission.
"""
import os,sys,hashlib,json
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for p in ['p99_work','p100_work','p101_work','p102_work','p103_work']:sys.path.insert(0,str(ROOT/p))
from p99_replay import test_arrays
from anchorcal import ref_proxy
from fingerprint import crossfit
from honest_risk_forest import design,scale,targets,leaf_estimator,regime,DELTAS
import numpy as np,pandas as pd
OUT=ROOT/'deliverables/P104'
def main():
    tr,q,C,p,D,pv,M,Mq,N,Nq,G,Gq,H,Hq,T4,P98,r=test_arrays()
    old=pd.read_csv(ROOT/'deliverables/P100/P100_candidate_not_submitted.csv');assert old.id.equals(q.id)
    pq=old.discount.to_numpy()
    z=np.load(ROOT/'p100_work/test_pressure_features.npz');F,Fq=z['F'],z['Fq']
    z=np.load(ROOT/'p100_work/test_fieldgate_ref.npz');S,T=z['S'],z['T']
    pr=ref_proxy(tr,C,p,M,N,G,H,F,r,S,T)['p100']
    A,B=crossfit(tr.reset_index(drop=True),q.reset_index(drop=True))
    X,V=design(tr,q,C,D,M,Mq,H,Hq,F,Fq,A,B)
    y=tr.discount.to_numpy();s=scale(C,pr,'relative');sq=scale(D,pq,'relative');Z=targets(y,pr,s,C)
    v,sd=leaf_estimator(X,V,Z,tr.seller_id.to_numpy(),regime(tr),regime(q),'cdf',5,103,trees=100)
    acts=np.maximum(0,pq[:,None]+sq[:,None]*DELTAS)
    expert=acts[np.arange(len(q)),v[:,:len(DELTAS)].argmax(1)]
    mask=(q.price_firm.eq(0)&q.seller_type.eq('private')&q.km.isna()).to_numpy()
    assert pd.read_csv(ROOT/'artifacts/data/sample_submission.csv').id.equals(q.id)
    diag={}
    for name in ['INDUCTIVE','TRANSDUCTIVE']:
        base=pd.read_csv(ROOT/f'deliverables/P103/P103_{name}_EXPLORATORY_not_submitted.csv');assert base.id.equals(q.id)
        b=base.discount.to_numpy();out=np.where(mask,expert,b)
        assert np.isfinite(out).all() and len(out)==3000 and ((out>=0)&(out<=100)).all()
        path=OUT/f'P104_GUARD_{name}_EXPLORATORY_not_submitted.csv'
        pd.DataFrame({'id':q.id,'discount':out}).to_csv(path,index=False)
        v=pd.read_csv(path);assert v.id.equals(q.id) and v.id.is_unique and np.allclose(v.discount,out,rtol=0,atol=1e-10)
        diag[name]={'rows':len(out),'segment_count':int(mask.sum()),'changed':int((abs(out-b)>1e-12).sum()),'mean_abs_change':float(abs(out-b).mean()),'min':float(out.min()),'max':float(out.max()),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    pd.DataFrame({'id':q.id,'P100':pq,'forest':expert,'segment':mask}).to_csv(ROOT/'p104_work/guard_test_expert.csv',index=False)
    (OUT/'P104_test_integrity.json').write_text(json.dumps(diag,indent=2));print(diag,flush=True)
if __name__=='__main__':main()
