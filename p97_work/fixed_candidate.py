"""P97 fixed spatial expert route. Replay selected rule on test with cached ref features."""
from kernel import *
import hashlib
def route_fixed(tr,q,C,y,p,D,pv,T4,P96,M,Mq):
    X=np.column_stack([C,M]);V=np.column_stack([D,Mq])
    a=.5*(T4+P96)
    V[:,:3]=np.maximum(0,V[:,:3]+(a-pv)[:,None])
    K=kernels(X,V,tr,q,'geo')
    spatial=med(fitcdf(K,y,.8,conditional=False))
    use=q.seller_type.eq('private').to_numpy()&q.price_firm.eq(0).to_numpy()
    return np.where(use,.75*P96+.25*spatial,P96),spatial
def main():
    d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages');q=pd.read_csv(ROOT/'artifacts/data/test.csv',usecols=lambda c:c!='n_messages')
    A=[np.load(ROOT/f'p95_work/testfeatures_{k}.npz') for k in range(5)]
    B=[np.load(ROOT/f'p96_work/test_market_{k}.npz') for k in range(5)]
    for a,b in zip(A,B):
        for k in ('it','iv','id'):assert np.array_equal(a[k],b[k])
    ii=np.concatenate([a['iv'] for a in A[:4]]);order=np.argsort(ii);assert np.array_equal(ii[order],np.arange(len(d)))
    assert np.array_equal(A[4]['id'],q.id.to_numpy(str))
    C=np.concatenate([a['C'] for a in A[:4]])[order];p=np.concatenate([a['p'] for a in A[:4]])[order];M=np.concatenate([b['M'] for b in B[:4]])[order]
    D=A[4]['C'];pv=A[4]['p'];Mq=B[4]['M'];z=np.load(ROOT/'artifacts/research/submission12/run1.npz');assert np.array_equal(z['id'],q.id.to_numpy(str))
    p96=pd.read_csv(ROOT/'deliverables/P96_candidate_not_submitted.csv');assert p96.id.equals(q.id);assert q.id.equals(pd.read_csv(ROOT/'artifacts/data/sample_submission.csv').id)
    pred,spatial=route_fixed(d,q,C,d.discount.to_numpy(),p,D,pv,z['T4'],p96.discount.to_numpy(),M,Mq)
    assert np.isfinite(pred).all() and np.all((pred>=0)&(pred<=100))
    dest=ROOT/'deliverables/P97_candidate_not_submitted.csv';pd.DataFrame(dict(id=q.id,discount=pred)).to_csv(dest,index=False)
    print(dict(rows=len(q),changed=int((abs(pred-p96.discount)>1e-10).sum()),min=float(pred.min()),max=float(pred.max()),mean_abs_change=float(abs(pred-p96.discount).mean()),sha256=hashlib.sha256(dest.read_bytes()).hexdigest()))
if __name__=='__main__':main()
