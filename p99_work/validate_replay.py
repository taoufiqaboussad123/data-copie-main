from p99_replay import *
from calibrate_hedonic import get_hed
import json
def main():
    rules=json.loads((ROOT/'deliverables/P99/selection.json').read_text())['rules'];which=sorted(set(k for seg,k,w in rules))
    s,f=84471613,1;d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv];N,Nq,_,_=get_transfer(s,f,it,iv);G,Gq=get_geo(s,f,it,iv);H,Hq=get_hed(s,f,it,iv)
    z=np.load(ROOT/f'p97_work/refpred_v2_calibrated_{s}_{f}.npz');assert np.array_equal(z['idx'],it);r={k:z[k] for k in z.files if k!='idx'}
    b=pd.read_csv(ROOT/f'deliverables/P98/oof_{s}.csv').set_index('idx').loc[iv];assert np.array_equal(b.id,q.id)
    p98=b.P98.to_numpy();ex=prepare_experts(tr,q,C,p,D,pv,M,Mq,N,Nq,G,Gq,H,Hq,T4,p98,r,which)
    for key,v in ex.items():
        fam,col=key.split('::');a=pd.read_csv(ROOT/f'p99_work/{fam}_{s}_{f}.csv');assert np.array_equal(iv,a.idx)
        err=np.max(abs(v-a[col].to_numpy()));print(key,'max error',err,flush=True);assert err<1e-8
    pred=route(q,p98,ex,rules);o=pd.read_csv(ROOT/f'deliverables/P99/oof_{s}.csv').set_index('idx').loc[iv];assert np.max(abs(pred-o.P99.to_numpy()))<1e-8
    print('P99 OOF max error',np.max(abs(pred-o.P99.to_numpy())),flush=True)
    q=pd.read_csv(ROOT/'artifacts/data/test.csv',usecols=lambda c:c!='n_messages');e=pd.read_csv(ROOT/'p99_work/test_experts.csv');target=pd.read_csv(ROOT/'deliverables/P99/P99_candidate_not_submitted.csv')
    assert e.id.equals(q.id) and target.id.equals(q.id)
    pred=route(q,e.P98.to_numpy(),{k:e[k].to_numpy() for k in which},rules)
    assert np.max(abs(pred-target.discount.to_numpy()))<1e-8
    print('P99 test route max error',np.max(abs(pred-target.discount.to_numpy())),flush=True)
if __name__=='__main__':main()
