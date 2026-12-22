"""P104 decision-tree-of-models gate, trained on inner OOF gains rather than
errors of externally scored candidates. Anchor is approximate P103, not exact
nested historical P103. Inherited reference features not strictly nested, but
outer query discount never used for model or router fitting.
"""
import os,sys,time
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for p in ['p99_work','p100_work','p101_work','p102_work','p103_work']:sys.path.insert(0,str(ROOT/p))
from structural import *
from residual import smooth_lad
from anchorcal import offset_fit
from calibrate_hedonic import get_hed,compact
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.decomposition import PCA
def base_features(tr,q,C,D,M,Mq,H,Hq,F,Fq,G,Gq,A,B):
    E,Eq=compact(H,M),compact(Hq,Mq)
    X=np.c_[C[:,:37],M,E,F,G,A];V=np.c_[D[:,:37],Mq,Eq,Fq,Gq,B]
    a,b,ca,cb=raw_design(tr,q)
    # Router is deliberately lower-dimensional than the candidate learners.
    U=np.c_[a[:,:28],C[:,:16],M[:,:8],G[:,[0,1,2,3,4,6,25,26,28,29,50,51,75,76]],A[:,:10]]
    W=np.c_[b[:,:28],D[:,:16],Mq[:,:8],Gq[:,[0,1,2,3,4,6,25,26,28,29,50,51,75,76]],B[:,:10]]
    return X,V,U,W
def suite(X,V,C,D,y,p,pq):
    return np.column_stack([
        smooth_lad(X,y,p,V,pq,'relative',.10,1.),
        smooth_lad(X,y,p,V,pq,'tail',.10,1.),
        offset_fit(X,V,C,D,y,p,pq,'atom',.06,True),
        offset_fit(X[:,:75],V[:,:75],C,D,y,p,pq,'atom',.06,True)])
def crossfit(tr,C,X,p):
    F=np.zeros((len(tr),4));seen=np.zeros(len(tr),bool);y=tr.discount.to_numpy()
    for a,b in GroupKFold(4).split(tr,groups=tr.seller_id):
        assert not set(tr.iloc[a].seller_id)&set(tr.iloc[b].seller_id)
        F[b]=suite(X[a],X[b],C[a],C[b],y[a],p[a],p[b]);seen[b]=True
    assert seen.all()
    return F
def gate(tr,q,U,V,p,pq,E,Eq):
    y=tr.discount.to_numpy()
    # Features include each query action to predict its normalized improvement.
    A=np.c_[U,p,np.log1p(p),E-p[:,None],np.std(E,axis=1),np.ptp(E,axis=1)]
    B=np.c_[V,pq,np.log1p(pq),Eq-pq[:,None],np.std(Eq,axis=1),np.ptp(Eq,axis=1)]
    im=SimpleImputer(strategy='median',keep_empty_features=True,add_indicator=True);a=im.fit_transform(A);b=im.transform(B);sc=StandardScaler().fit(a);a=np.clip(sc.transform(a),-4,4);b=np.clip(sc.transform(b),-4,4)
    # Conservative candidate actions, ranked by original-MAE gain.
    moves=np.column_stack([E-p[:,None],.35*(E-p[:,None]),.65*(E-p[:,None])])
    mq=np.column_stack([Eq-pq[:,None],.35*(Eq-pq[:,None]),.65*(Eq-pq[:,None])])
    g=np.abs(y-p)[:,None]-np.abs(y[:,None]-(p[:,None]+moves))
    norm=g/np.maximum(abs(moves),.1)
    out={}
    for kind in ['ridge150','ridge450','tree3','hgb']:
        pred=[]
        for k in range(moves.shape[1]):
            w=np.minimum(abs(moves[:,k]),4.)+.10
            if kind.startswith('ridge'):model=Ridge(alpha=float(kind[5:]))
            elif kind=='tree3':model=DecisionTreeRegressor(max_depth=3,min_samples_leaf=100,random_state=104)
            else:model=HistGradientBoostingRegressor(max_iter=90,max_leaf_nodes=9,min_samples_leaf=45,l2_regularization=20,learning_rate=.04,random_state=104)
            model.fit(a,norm[:,k],sample_weight=w);pred.append(model.predict(b))
        score=np.column_stack(pred)
        for pen in [.0,.08,.16]:
            rank=(score-pen)*abs(mq);which=rank.argmax(1);best=rank[np.arange(len(q)),which];delta=mq[np.arange(len(q)),which]
            pred=np.maximum(0,pq+np.where(best>0,delta,0))
            out[f'{kind}_{pen}']=pred
    # fixed pool alternative, avoids action winner's curse
    out['pool_03']=np.maximum(0,pq+.30*(Eq.mean(1)-pq))
    return out
def experts(tr,q,C,D,M,Mq,H,Hq,F,Fq,G,Gq,A,B,p,pq):
    X,V,U,W=base_features(tr,q,C,D,M,Mq,H,Hq,F,Fq,G,Gq,A,B)
    e=crossfit(tr,C,X,p);eq=suite(X,V,C,D,tr.discount.to_numpy(),p,pq)
    return gate(tr,q,U,W,p,pq,e,eq),e,eq
def run(job):
    s,f=job;t=time.time();d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv]
    H,Hq=get_hed(s,f,it,iv);z=np.load(ROOT/f'p100_work/pressure_features_{s}_{f}.npz');assert np.array_equal(z['it'],it);F,Fq=z['F'],z['Fq']
    z=np.load(ROOT/f'p104_work/aligned_ref_{s}_{f}.npz');assert np.array_equal(z['it'],it);pr=z['p103']
    z=np.load(ROOT/f'p103_work/graph_features_{s}_{f}.npz');assert np.array_equal(z['it'],it);G,Gq=z['G'],z['Gq']
    z=np.load(ROOT/f'p102_work/fingerprint_features_{s}_{f}.npz');assert np.array_equal(z['it'],it);A,B=z['A'],z['B']
    ref=pd.read_csv(ROOT/f'deliverables/P103/oof_{s}.csv').set_index('idx').loc[iv];assert np.array_equal(ref.id,q.id)
    out,e,eq=experts(tr,q,C,D,M,Mq,H,Hq,F,Fq,G,Gq,A,B,pr,ref.INDUCTIVE.to_numpy())
    np.savez_compressed(ROOT/f'p104_work/risk_ref_{s}_{f}.npz',it=it,iv=iv,E=e,Eq=eq)
    res=pd.DataFrame(dict(idx=iv,fold=f,y=q.discount.to_numpy(),P103=ref.INDUCTIVE.to_numpy(),P103T=ref.TRANSDUCTIVE.to_numpy(),**out));res.to_csv(ROOT/f'p104_work/risk_{s}_{f}.csv',index=False)
    print(s,f,round(time.time()-t,1),'base',round(abs(res.y-res.P103).mean(),5),'best',sorted((float(abs(res.y-v).mean()),k) for k,v in out.items())[:5],flush=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true');a=p.parse_args()
    jobs=[(s,f) for s in SEEDS for f in range(1,6)]
    jobs=[jobs[0],jobs[5]] if a.pilot else [j for j in jobs if not (ROOT/f'p104_work/risk_{j[0]}_{j[1]}.csv').exists()]
    with ProcessPoolExecutor(max_workers=3) as ex:list(ex.map(run,jobs))
