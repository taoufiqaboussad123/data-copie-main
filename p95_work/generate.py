from surrogate import *
from tail_specialist import fit_distribution
from anchor_trial import ord_anchor
def combine(p94,missing,tail,ordp):
    return np.where(missing,.6*p94+.4*tail,np.where(p94>.3,.6*p94+.4*ordp,p94))
def main():
    d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    q=pd.read_csv(ROOT/'artifacts/data/test.csv',usecols=lambda c:c!='n_messages')
    v=[np.load(ROOT/f'p95_work/testfeatures_{i}.npz') for i in range(5)]
    ii=np.concatenate([x['iv'] for x in v[:4]]);order=np.argsort(ii);assert np.array_equal(ii[order],np.arange(len(d)))
    C,p=[np.concatenate([x[k] for x in v[:4]])[order] for k in ['C','p']];D,pv=[v[4][k] for k in ['C','p']]
    assert np.array_equal(v[4]['id'],q.id.to_numpy(str))
    with np.load(ROOT/'artifacts/research/submission12/run1.npz') as z:
        assert np.array_equal(q.id.to_numpy(str),z['id']);T4=z['T4'];assert np.allclose(T4,.5*(z['S11']+z['T3']),atol=1e-10,rtol=0)
    p94=pd.read_csv(ROOT/'deliverables/P94_candidate_not_submitted.csv');assert p94.id.equals(q.id)
    p94=p94.discount.to_numpy();y=d.discount.to_numpy(float)
    tail=median(fit_distribution(C,y,p,D,pv,'log',weight=3.))
    op=ord_anchor(C,y,p,D,pv,{'blend':.5*(p94+T4)})['blend1.0']
    pred=combine(p94,q.km.isna().to_numpy(),tail,op)
    assert np.isfinite(pred).all() and np.all((pred>=0)&(pred<=100))
    sample=pd.read_csv(ROOT/'artifacts/data/sample_submission.csv');assert sample.id.equals(q.id)
    pd.DataFrame({'id':q.id,'discount':pred}).to_csv(ROOT/'deliverables/P95_candidate_not_submitted.csv',index=False)
    print('Candidate P95 generated, no submission. Mean displacement from P94:',abs(pred-p94).mean(),flush=True)
if __name__=='__main__':main()
