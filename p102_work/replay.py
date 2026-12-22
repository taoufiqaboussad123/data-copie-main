"""Replay exploratory P101/P102 combination, never submit to Kaggle.
Requires historical archives and full-test feature caches. Uses only train y.
"""
import os,sys,json,hashlib
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for p in ['p99_work','p100_work','p101_work']:sys.path.insert(0,str(ROOT/p))
from p99_replay import test_arrays
from structural import *
from anchorcal import ref_proxy
from jointfield import experts as joint_experts
from latent import experts as latent_experts
from fingerprint import crossfit
from calibrate_hedonic import compact
from residual import smooth_lad

def main():
    tr,q,C,p,D,pv,M,Mq,N,Nq,G,Gq,H,Hq,T4,P98,r=test_arrays()
    base=pd.read_csv(ROOT/'deliverables/P100/P100_candidate_not_submitted.csv');assert base.id.equals(q.id)
    pred=base.discount.to_numpy()
    z=np.load(ROOT/'p100_work/test_pressure_features.npz');F,Fq=z['F'],z['Fq']
    z=np.load(ROOT/'p100_work/test_fieldgate_ref.npz');S,T=z['S'],z['T']
    ref=ref_proxy(tr,C,p,M,N,G,H,F,r,S,T)
    # only the chosen configurations, same budget as the evaluated folds
    joint,jd=joint_experts(tr,q,C,D,M,Mq,N,Nq,G,Gq,H,Hq,F,Fq,['joint_gauss'])
    print('joint done',jd,flush=True)
    latent,ld=latent_experts(tr,q,C,D,M,Mq,N,Nq,G,Gq,H,Hq,F,Fq,['latent4'])
    print('latent done',ld,flush=True)
    A,B=crossfit(tr.reset_index(drop=True),q.reset_index(drop=True))
    E,Eq=compact(H,M),compact(Hq,Mq)
    X=np.c_[C[:,:37],M,E,F,A];V=np.c_[D[:,:37],Mq,Eq,Fq,B]
    finger=smooth_lad(X,tr.discount.to_numpy(),ref['p100'],V,pred,'relative',.10,1.)
    print('fingerprint done',flush=True)
    firm=q.price_firm.eq(1).to_numpy();private=q.seller_type.eq('private').to_numpy();missing=q.km.isna().to_numpy();old=(2019-q.reg_year>=12).to_numpy()&~missing
    dealer=~firm&~private;pk=~firm&private&~missing
    delta=.30*dealer*(joint['joint_gauss']-pred)+.20*old*(latent['latent4']-pred)+.10*pk*(finger-pred)
    out=np.maximum(0,pred+delta);assert np.isfinite(out).all() and ((out>=0)&(out<=100)).all()
    assert pd.read_csv(ROOT/'artifacts/data/sample_submission.csv').id.equals(q.id)
    pd.DataFrame({'id':q.id,'P100':pred,'joint_gauss':joint['joint_gauss'],'latent4':latent['latent4'],'fingerprint_lad_relative':finger}).to_csv(ROOT/'p102_work/test_experts.csv',index=False)
    path=ROOT/'deliverables/P102/P102_EXPLORATORY_not_submitted.csv';pd.DataFrame({'id':q.id,'discount':out}).to_csv(path,index=False)
    diag=dict(rows=len(out),changed=int((abs(out-pred)>1e-12).sum()),mean_abs_change=float(abs(out-pred).mean()),min=float(out.min()),max=float(out.max()),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),joint=jd,latent=ld)
    (ROOT/'deliverables/P102/P102_test_integrity.json').write_text(json.dumps(diag,indent=2))
    print(diag,flush=True)
if __name__=='__main__':main()
