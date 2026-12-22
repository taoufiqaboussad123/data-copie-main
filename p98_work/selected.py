"""Reproduce selected P98 expert models with the P92–P97 cached pipeline.

Run from the archive root (same layout as the earlier packs).
Python 3.12, numpy/pandas/scipy/scikit-learn, P97 modules.
No query targets or n_messages. No Kaggle access.
"""
from calibrate_transfer import *
from censored_mixture import fit_mixture
from residual import proxies,ordinal
from moe import calibrated_experts
from calibrate_geo import atom_heads,get_geo
import hashlib
import argparse


def arrays_for_test():
    d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    q=pd.read_csv(ROOT/'artifacts/data/test.csv',usecols=lambda c:c!='n_messages')
    sets=[[np.load(ROOT/name.format(k=k)) for k in range(5)] for name in [
        'p95_work/testfeatures_{k}.npz','p96_work/test_market_{k}.npz','p98_work/test_transfer_{k}.npz','p98_work/test_geo_{k}.npz']]
    A,B,E,H=sets
    for a,b,e,h in zip(A,B,E,H):
        for k in ('it','iv','id'):
            assert np.array_equal(a[k],b[k]) and np.array_equal(a[k],e[k]) and np.array_equal(a[k],h[k])
    ii=np.concatenate([a['iv'] for a in A[:4]]);order=np.argsort(ii)
    assert np.array_equal(ii[order],np.arange(len(d)))
    assert np.array_equal(A[4]['id'],q.id.to_numpy(str))
    cat=lambda L,k:np.concatenate([a[k] for a in L[:4]])[order]
    C,p,D,pv=cat(A,'C'),cat(A,'p'),A[4]['C'],A[4]['p']
    M,Mq,N,Nq=cat(B,'M'),B[4]['M'],cat(E,'N'),E[4]['N']
    z=np.load(ROOT/'artifacts/research/submission12/run1.npz')
    assert np.array_equal(z['id'],q.id.to_numpy(str))
    b=pd.read_csv(ROOT/'deliverables/P97/candidate_not_submitted.csv')
    assert b.id.equals(q.id) and q.id.equals(pd.read_csv(ROOT/'artifacts/data/sample_submission.csv').id)
    return A,d,q,C,p,D,pv,M,Mq,N,Nq,cat(H,'G'),H[4]['G'],z['T4'],b.discount.to_numpy()
def inner(job):
    ia,ib,C,p,M,d=job
    assert not set(d.seller_id.iloc[ia])&set(d.seller_id.iloc[ib])
    r=calibrated_experts(C[ia],d.discount.iloc[ia].to_numpy(),p[ia],C[ib],p[ib],M[ia],M[ib],d.iloc[ia],d.iloc[ib])
    return ib,r
def expert_predict(C,y,p,D,pv,T4,P97,M,Mq,N,Nq,G,Gq,tr,q,r):
    sel=np.r_[np.arange(11),np.arange(11,N.shape[1],6),np.arange(12,N.shape[1],6),np.arange(13,N.shape[1],6)]
    X=np.column_stack([C,M,N[:,sel]]);V=np.column_stack([D,Mq,Nq[:,sel]])
    anchor=.5*(T4+P97);pr=proxies(r,tr,p)['proxy']
    correction=ordinal(X,y,pr,V,P97,'tail',1.)
    R=np.column_stack([C[:,:37],M,G]);Q=np.column_stack([D[:,:37],Mq,Gq])
    S=np.column_stack([R,N[:,sel]]);Sq=np.column_stack([Q,Nq[:,sel]])
    transfer=weight_ord(S,y,p,Sq,pv,anchor,1.)
    F=fit_distribution(R,y,p,Q,pv,'log',weight=1.,lam=.075)
    mask=lambda a:(a.seller_type.eq('private')&a.price_firm.eq(0)).to_numpy()
    firm=atom_heads(R,y,Q,mask(tr),mask(q),F,'log')
    return correction,transfer,firm
def route(q,p,correction,transfer,firm,aggressive=False):
    f=q.price_firm.eq(1).to_numpy();m=(q.seller_type.eq('private')&q.price_firm.eq(0)&q.km.isna()).to_numpy()
    out=p+.25*(correction-p)+np.where(m,.25*(transfer-p),0)
    out+=np.where(f,(.40 if aggressive else .15)*(firm-p),0)
    return np.where(~f&(out>.3)&(out<=1.25),.3,out)
def test_predict():
    A,d,q,C,p,D,pv,M,Mq,N,Nq,G,Gq,T4,P97=arrays_for_test()
    path=ROOT/'p98_work/test_refpred.npz'
    if not path.exists():
        rr={}
        with ProcessPoolExecutor(max_workers=4) as ex:
            for ib,r in ex.map(inner,[(a['it'],a['iv'],C,p,M,d) for a in A[:4]]):
                for k,v in r.items():rr.setdefault(k,np.full(len(d),np.nan))[ib]=v
        assert all(np.isfinite(v).all() for v in rr.values())
        np.savez_compressed(path,idx=np.arange(len(d)),**rr)
    z=np.load(path);assert np.array_equal(z['idx'],np.arange(len(d)));r={k:z[k] for k in z.files if k!='idx'}
    vals=expert_predict(C,d.discount.to_numpy(),p,D,pv,T4,P97,M,Mq,N,Nq,G,Gq,d,q,r)
    pd.DataFrame(dict(id=q.id,P97=P97,residual=vals[0],mileage=vals[1],firm=vals[2])).to_csv(ROOT/'p98_work/test_experts.csv',index=False)
    out=ROOT/'deliverables/P98';out.mkdir(parents=True,exist_ok=True)
    for ag,file in [(False,'P98_candidate_not_submitted.csv'),(True,'P98_aggressive_not_submitted.csv')]:
        pred=route(q,P97,*vals,aggressive=ag)
        assert np.all(np.isfinite(pred)) and np.all((pred>=0)&(pred<=100))
        dest=out/file;pd.DataFrame(dict(id=q.id,discount=pred)).to_csv(dest,index=False)
        print(file,dict(rows=len(q),changed=int((abs(pred-P97)>1e-10).sum()),mean_abs_change=float(abs(pred-P97).mean()),min=float(pred.min()),max=float(pred.max()),sha256=hashlib.sha256(dest.read_bytes()).hexdigest()),flush=True)
def validate():
    d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    for s,f in [(84471613,1)]:
        it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d)
        tr,q=d.iloc[it],d.iloc[iv]
        N,Nq,_,_=get_transfer(s,f,it,iv);G,Gq=get_geo(s,f,it,iv)
        b=pd.read_csv(ROOT/f'deliverables/P97/oof_{s}.csv').set_index('idx').loc[iv]
        z=np.load(ROOT/f'p97_work/refpred_v2_calibrated_{s}_{f}.npz');assert np.array_equal(z['idx'],it)
        r={k:z[k] for k in z.files if k!='idx'}
        vals=expert_predict(C,tr.discount.to_numpy(),p,D,pv,T4,b.P97.to_numpy(),M,Mq,N,Nq,G,Gq,tr,q,r)
        h=pd.read_csv(ROOT/f'p98_work/residual_{s}_{f}.csv');a=pd.read_csv(ROOT/f'p98_work/geocal_{s}_{f}.csv')
        for v,ref in zip(vals,[h['proxy_tail_ord_1.0'],a['geo_econ_ord_1.0'],a['geo_atom_log']]):
            assert np.allclose(v,ref,atol=1e-9,rtol=0)
            print('parity max error',np.max(abs(v-ref)),flush=True)
if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('--validate',action='store_true');a=arg.parse_args()
    if a.validate:validate()
    else:test_predict()

