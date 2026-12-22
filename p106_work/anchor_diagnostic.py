"""NON-NESTED diagnostic only: calibrate actual archived external P104 OOF
predictions, using disjoint meta-folds and the other historical seed for meta
training. The base learners may have seen the meta-validation targets in their
own training; therefore this is NOT independent validation and must NOT be
used as proof of score or candidate selection. No test prediction is produced.
Purpose: estimate whether proxy mismatch is worth solving with exact nesting."""
import os,sys,time,json
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for pth in ['p99_work','p100_work','p101_work','p102_work','p103_work','p104_work','p105_work']:sys.path.insert(0,str(ROOT/pth))
from structural import *
from residual import smooth_lad
from anchorcal import offset_fit
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
def read(s,d):
    q=pd.read_csv(ROOT/f'deliverables/P104/oof_P104_{s}.csv').set_index('idx').sort_index()
    o=pd.read_csv(ROOT/f'deliverables/P100/oof_{s}.csv').set_index('idx').sort_index()
    assert np.array_equal(q.id,d.id) and np.array_equal(o.id,d.id) and np.allclose(q.y,d.discount)
    C=np.zeros((len(d),37));seen=np.zeros(len(d),bool)
    for f in range(1,6):
        it,iv,a,p,b,pv,M,Mq,T4=cached_arrays(s,f,d);C[iv]=b[:,:37];seen[iv]=True
    assert seen.all()
    P=np.c_[q.P103T_P104,q.P103_P104,q.P103T,q.P103,q.P102_plus,q.P100,o.P99,o.P98,o.P97,o.P96,o.T4]
    return C,P
def mixer(A,B,P,Q,y,lam):
    # softmax mixture of 11 historical point experts, shrink prior towards P104.
    # Fit small covariate-dependent logits with smoothed absolute error.
    im=SimpleImputer(strategy='median',keep_empty_features=True);a=im.fit_transform(A);b=im.transform(B);sc=StandardScaler().fit(a);a=np.clip(sc.transform(a),-4,4);b=np.clip(sc.transform(b),-4,4)
    pc=PCA(n_components=20,svd_solver='randomized',random_state=106).fit(a)
    a=np.c_[np.ones(len(a)),pc.transform(a)/np.sqrt(np.maximum(pc.explained_variance_,.5))]
    b=np.c_[np.ones(len(b)),pc.transform(b)/np.sqrt(np.maximum(pc.explained_variance_,.5))]
    n,k=a.shape;m=P.shape[1];prior=np.log(np.r_[.55,.15,.08,.045,.045,.04,.025,.025,.02,.015,.005])
    assert len(prior)==m
    def fun(w):
        w=w.reshape(k,m);W=softmax(a@w+prior,axis=1);p=(W*P).sum(1)
        r=p-y;g=r/np.sqrt(r*r+.035);G=(g[:,None]*W*(P-p[:,None]))/n
        return np.sqrt(r*r+.035).mean()+lam*np.sum(w*w), (a.T@G+2*lam*w).ravel()
    opt=minimize(fun,np.zeros(k*m),jac=True,method='L-BFGS-B',options={'maxiter':180,'ftol':1e-10})
    return (softmax(b@opt.x.reshape(k,m)+prior,axis=1)*Q).sum(1)
def fit(d,meta,C,P,D,Q,it,iv):
    y=d.discount.to_numpy()[it];p=P[it,0];pq=Q[iv,0]
    a,b=meta[it],meta[iv]
    # All features use same columns and semantics for both historical seeds.
    X=np.c_[C[it],a,P[it]-p[:,None]];V=np.c_[D[iv],b,Q[iv]-pq[:,None]]
    out={}
    for kind in ['relative','tail']:
        for lam in [.06,.2]:
            out[f'lad_{kind}_{lam}']=smooth_lad(X,y,p,V,pq,kind,lam,1.)
    out['cdf']=offset_fit(X,V,C[it],D[iv],y,p,pq,'atom',.08,True)
    for lam in [.02,.08]:
        out[f'mix_{lam}']=mixer(a,b,P[it],Q[iv],y,lam)
    # Direct gradient boosted median residual calibrated to true OOF anchors.
    for scale in [np.ones(len(p)),1+.35*p]:
        qscale=np.ones(len(pq)) if scale[0]==1 and np.all(scale==1) else 1+.35*pq
        im=SimpleImputer(strategy='median',keep_empty_features=True,add_indicator=True);A=im.fit_transform(X);B=im.transform(V)
        model=HistGradientBoostingRegressor(loss='quantile',quantile=.5,max_iter=120,max_leaf_nodes=9,min_samples_leaf=45,l2_regularization=14,learning_rate=.045,random_state=106)
        model.fit(np.c_[A,p],(y-p)/scale,sample_weight=scale)
        out['hgb_abs' if np.all(scale==1) else 'hgb_relative']=np.maximum(0,pq+qscale*model.predict(np.c_[B,pq]))
    return out
if __name__=='__main__':
    d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    raw,_,ca,_=raw_design(d,d);_,_,ga,_,xy,_=geo_basis(d,d)
    z=np.load(ROOT/'p106_work/features_all.npz');assert np.array_equal(z['id'][:len(d)],d.id)
    meta=np.c_[raw,ca,ga,xy,z['AE'][:len(d)],z['Inv'][:len(d)]]
    cp={s:read(s,d) for s in SEEDS}
    folds=json.loads((ROOT/'deliverables/P106/group_folds.json').read_text())
    for s,t in [(SEEDS[0],SEEDS[1]),(SEEDS[1],SEEDS[0])]:
        C,P=cp[t];D,Q=cp[s]
        rows=[]
        for f in folds:
            it,iv=np.array(f['train_idx']),np.array(f['valid_idx']);assert not set(d.iloc[it].seller_id)&set(d.iloc[iv].seller_id)
            out=fit(d,meta,C,P,D,Q,it,iv)
            rows.append(pd.DataFrame(dict(idx=iv,fold=f['fold'],id=d.id.iloc[iv].to_numpy(),y=d.discount.iloc[iv].to_numpy(),T=Q[iv,0],**out)))
            print(s,f['fold'],sorted((float(abs(rows[-1].y-(Q[iv,0]+.3*(v-Q[iv,0]))).mean()),k) for k,v in out.items())[:3],flush=True)
        pd.concat(rows).sort_values('idx').to_csv(ROOT/f'p106_work/diagnostic_{s}.csv',index=False)
