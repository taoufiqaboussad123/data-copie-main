"""Exploratory second candidate: conditional hierarchy and jointtree additions.
The fixed weights were selected on reused historical OOF, not new test data.
No automatic submission. Reuse selected P102 test experts."""
import os,sys,json,hashlib
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for p in ['p99_work','p100_work','p101_work']:sys.path.insert(0,str(ROOT/p))
from p99_replay import test_arrays
from structural import *
from anchorcal import ref_proxy
from fingerprint import crossfit
from jointtree import design,fit as tree_fit
from hierarchical import fit as hier_fit
sys.path.insert(0,str(ROOT/'p102_work'))
from evaluate import load,get_masks,score,boot,SEEDS
def main():
    tr,q,C,p,D,pv,M,Mq,N,Nq,G,Gq,H,Hq,T4,P98,r=test_arrays()
    old=pd.read_csv(ROOT/'p102_work/test_experts.csv');assert old.id.equals(q.id)
    pred=old.P100.to_numpy()
    z=np.load(ROOT/'p100_work/test_pressure_features.npz');F,Fq=z['F'],z['Fq']
    z=np.load(ROOT/'p100_work/test_fieldgate_ref.npz');S,T=z['S'],z['T']
    ref=ref_proxy(tr,C,p,M,N,G,H,F,r,S,T)
    # hierarchy previously evaluated on raw groups and reference proxy.
    hi=hier_fit(tr.reset_index(drop=True),q.reset_index(drop=True),C,D,ref['p100'],pred)['lad_0.004']
    print('hierarchical done',flush=True)
    A,B=crossfit(tr.reset_index(drop=True),q.reset_index(drop=True))
    X,V=design(tr,q,C,D,M,Mq,H,Hq,F,Fq,A,B)
    tree=tree_fit(X,V,C,D,tr.discount.to_numpy(),'raw',3,0)['raw_depth3_focus0_joint_180']
    print('jointtree done',flush=True)
    mask=get_masks(q);orig=pd.read_csv(ROOT/'deliverables/P102/P102_EXPLORATORY_not_submitted.csv');assert orig.id.equals(q.id)
    for c,v in [('hierarchical_lad_0.004',hi),('raw_depth3_focus0_joint_180',tree)]:old[c]=v
    old.to_csv(ROOT/'p102_work/test_experts_plus.csv',index=False)
    out=np.maximum(0,orig.discount.to_numpy()+.10*mask['private_flex_known']*(hi-pred)+.30*mask['old_dealer_known']*(tree-pred))
    assert np.isfinite(out).all() and ((out>=0)&(out<=100)).all()
    assert pd.read_csv(ROOT/'artifacts/data/sample_submission.csv').id.equals(q.id)
    path=ROOT/'deliverables/P102/P102_PLUS_EXPLORATORY_not_submitted.csv'
    pd.DataFrame({'id':q.id,'discount':out}).to_csv(path,index=False)
    # recreate exact OOF plus on the historical folds.
    aa=load('jointfield',101);l=load('latent',101);b=load('fingerprint',102);h=load('hierarchical',102);j=load('jointtree',102)
    mm=get_masks(tr.iloc[aa.idx]);p=aa.P100
    pred_oof=np.maximum(0,p+.30*mm['dealer_flex']*(aa.joint_gauss-p)+.20*mm['old_km_known']*(l.latent4-p)+.10*mm['private_flex_known']*(b.fingerprint_lad_relative-p)+.10*mm['private_flex_known']*(h['lad_0.004']-p)+.30*mm['old_dealer_known']*(j.raw_depth3_focus0_joint_180-p))
    for s in SEEDS:
        i=aa.seed==s
        pd.DataFrame({'idx':aa.idx[i],'id':tr.iloc[aa.idx[i]].id.to_numpy(),'fold':aa.fold[i],'y':aa.y[i],'P100':p[i],'P102_plus':pred_oof[i]}).to_csv(ROOT/f'deliverables/P102/oof_plus_{s}.csv',index=False)
    mae,gain,wins,g1,g2=score(aa,pred_oof)
    diag=dict(rows=len(out),changed=int((abs(out-pred)>1e-12).sum()),mean_abs_change=float(abs(out-pred).mean()),min=float(out.min()),max=float(out.max()),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),oof_mae=float(mae),oof_gain=float(gain),wins=int(wins),seed_gains=[float(g1),float(g2)],bootstrap=boot(aa,pred_oof).tolist())
    (ROOT/'deliverables/P102/P102_plus_integrity.json').write_text(json.dumps(diag,indent=2))
    print(diag,flush=True)
if __name__=='__main__':main()
