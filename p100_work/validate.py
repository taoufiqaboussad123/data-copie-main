"""Replay selected experts on one historical fold from the frozen inner feature
blocks; verify OOF/test routing and IDs. Does not rebuild historic T4 or features."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'p99_work'))
from structural import *
from calibrate_hedonic import get_hed,compact
from residual import proxies
from replay import pressure_selected,apply
from converge2500 import experts
from hard import local_lad
import json

def main():
    s,f=84471613,1
    d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv]
    N,Nq,_,_=get_transfer(s,f,it,iv);G,Gq=get_geo(s,f,it,iv);H,Hq=get_hed(s,f,it,iv)
    z=np.load(ROOT/f'p100_work/pressure_features_{s}_{f}.npz');assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv);F,Fq=z['F'],z['Fq']
    z=np.load(ROOT/f'p97_work/refpred_v2_calibrated_{s}_{f}.npz');assert np.array_equal(z['idx'],it);r={k:z[k] for k in z.files if k!='idx'}
    ref=pd.read_csv(ROOT/f'deliverables/P99/oof_{s}.csv').set_index('idx').loc[iv];assert np.array_equal(q.id,ref.id);P99=ref.P99.to_numpy()
    pp=pressure_selected(tr,q,C,p,D,pv,M,Mq,H,Hq,P99,r,F,Fq)
    j=np.r_[np.arange(11),np.arange(11,N.shape[1],6),np.arange(12,N.shape[1],6),np.arange(13,N.shape[1],6)];E,Eq=compact(H,M),compact(Hq,Mq)
    A=np.c_[C,M,N[:,j],G,E,F];B=np.c_[D,Mq,Nq[:,j],Gq,Eq,Fq]
    hp=local_lad(A,B,C,D,tr.discount.to_numpy(),proxies(r,tr,p)['proxy'],P99,tr,q,0.,'tail')
    sp,diag=experts(tr,q,C,D,M,Mq,N,Nq,G,Gq,H,Hq)
    for family,col,v in [('pressure','compact_lad_relative',pp),('hard','rich_lad_0.0_tail',hp),('converge2500','field_four_2500',sp)]:
        a=pd.read_csv(ROOT/f'p100_work/{family}_{s}_{f}.csv').set_index('idx').loc[iv];err=np.max(abs(a[col]-v));assert err<1e-8,(family,err);print('first fold',family,'max_abs',err,flush=True)
    sel=json.loads((ROOT/'deliverables/P100/selection.json').read_text())
    for s in SEEDS:
        a=pd.read_csv(ROOT/f'deliverables/P100/oof_{s}.csv');q=d.iloc[a.idx];assert np.array_equal(a.id,q.id) and np.array_equal(a.y,q.discount)
        r=apply(sel['rules'],q,a.P99.to_numpy(),{k:a[k].to_numpy() for k in a if '::' in k})
        err=np.max(abs(r-a.P100));assert err<1e-8;print('OOF route',s,'max_abs',err,flush=True)
    q=pd.read_csv(ROOT/'artifacts/data/test.csv');a=pd.read_csv(ROOT/'p100_work/test_experts.csv');b=pd.read_csv(ROOT/'p100_work/test_extra_experts.csv');v=pd.read_csv(ROOT/'deliverables/P100/P100_candidate_not_submitted.csv');assert q.id.equals(a.id) and q.id.equals(b.id) and q.id.equals(v.id)
    E={k:t[k].to_numpy() for t in [a,b] for k in t if '::' in k}
    r=apply(sel['rules'],q,a.P99.to_numpy(),E);err=np.max(abs(r-v.discount));assert err<1e-8;print('test route max_abs',err,'rows',len(v),flush=True)
if __name__=='__main__':main()
