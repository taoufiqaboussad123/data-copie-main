"""P100: full-test replay of shortlisted branches; no test labels or submission."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'p99_work'))
from p99_replay import test_arrays,masks
from structural import *
from calibrate_hedonic import compact
from residual import smooth_lad,proxies
from pressure import crossfit
from modulated import experts as mod_experts
from converge import experts as long_expert
from inverse import experts as inverse_experts
from fieldgate import inner,experts as gate_experts
import json,hashlib

def pressure_selected(tr,q,C,p,D,pv,M,Mq,H,Hq,P99,r,F,Fq):
    E,Eq=compact(H,M),compact(Hq,Mq)
    A=np.c_[C[:,:37],M,E,F];B=np.c_[D[:,:37],Mq,Eq,Fq]
    return smooth_lad(A,tr.discount.to_numpy(),proxies(r,tr,p)['proxy'],B,P99,'relative',.10,1.)
def prepare():
    tr,q,C,p,D,pv,M,Mq,N,Nq,G,Gq,H,Hq,T4,P98,r=test_arrays()
    old=pd.read_csv(ROOT/'deliverables/P99/P99_candidate_not_submitted.csv');assert old.id.equals(q.id);P99=old.discount.to_numpy()
    oldex=pd.read_csv(ROOT/'p99_work/test_experts.csv');assert oldex.id.equals(q.id)
    Sq=oldex['geofield::raw_3_0.02'].to_numpy()
    print('pressure',flush=True)
    F,Fq=crossfit(tr,q);np.savez_compressed(ROOT/'p100_work/test_pressure_features.npz',F=F,Fq=Fq)
    pp=pressure_selected(tr,q,C,p,D,pv,M,Mq,H,Hq,P99,r,F,Fq)
    print('modulated',flush=True)
    mods,diag=mod_experts(tr,q,C,D,M,Mq,N,Nq,G,Gq,H,Hq,['field_four'])
    print('modulated optimization',diag,flush=True)
    Tq=mods['field_four']
    print('converge',flush=True)
    Tlong,longdiag=long_expert(tr,q,C,D,M,Mq,N,Nq,G,Gq,H,Hq)
    print('long optimization',longdiag,flush=True)
    print('inverse',flush=True)
    inv=inverse_experts(tr,q,H,Hq)
    print('gate',flush=True)
    S,T=inner(tr,C,M,N,G,H);np.savez_compressed(ROOT/'p100_work/test_fieldgate_ref.npz',S=S,T=T)
    gt,weights=gate_experts(tr,q,C,D,M,Mq,N,Nq,G,Gq,H,Hq,P99,Sq,Tq,(S,T))
    out={'pressure::compact_lad_relative':pp,'modulated::field_four':Tq,'converge::field_four_long':Tlong,
         **{'inverse::'+k:v for k,v in inv.items()},**{'fieldgate::'+k:v for k,v in gt.items()}}
    i=masks(q)['private_flex_known']
    out.update({'fieldgate::fixed_'+str(a):np.maximum(0,P99+.4*a*i*(Tq-Sq)) for a in [.25,.5,.75,1.]})
    pd.DataFrame({'id':q.id,'P99':P99,**out}).to_csv(ROOT/'p100_work/test_experts.csv',index=False)
    print('prepared',len(q),flush=True)

def apply(rules,q,p,experts):
    m=masks(q);out=p.copy()
    for g,c,w in rules:out+=w*m[g]*(experts[c]-p)
    return np.maximum(0,out)
def finish():
    q=pd.read_csv(ROOT/'artifacts/data/test.csv');d=pd.read_csv(ROOT/'p100_work/test_experts.csv');assert q.id.equals(d.id)
    p=d.P99.to_numpy();m=masks(q);experts={k:d[k].to_numpy() for k in d if '::' in k}
    extra=pd.read_csv(ROOT/'p100_work/test_extra_experts.csv');assert extra.id.equals(q.id)
    experts.update({k:extra[k].to_numpy() for k in extra if '::' in k})
    sel=json.loads((ROOT/'deliverables/P100/selection.json').read_text())
    for name,r in [('selected',sel['rules']),('aggressive',sel['aggressive_rules'])]:
        pred=apply(r,q,p,experts);assert np.isfinite(pred).all() and (pred>=0).all() and (pred<=100).all()
        assert pd.read_csv(ROOT/'artifacts/data/sample_submission.csv').id.equals(q.id)
        path=ROOT/('deliverables/P100/P100_candidate_not_submitted.csv' if name=='selected' else 'deliverables/P100/P100_aggressive_not_submitted.csv')
        pd.DataFrame(dict(id=q.id,discount=pred)).to_csv(path,index=False)
        print(name,dict(rows=len(pred),changed=int((abs(pred-p)>1e-10).sum()),mean_change=float(abs(pred-p).mean()),min=float(pred.min()),max=float(pred.max()),sha256=hashlib.sha256(path.read_bytes()).hexdigest()),flush=True)
if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser();a.add_argument('--finish',action='store_true');args=a.parse_args()
    if args.finish:finish()
    else:prepare()
