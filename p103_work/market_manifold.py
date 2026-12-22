"""P103 market manifold: cross-fitted auxiliary price and km prediction.
The full official covariates (train and test) are permitted only if competition
rules allow transductive covariate-only learning. No discount, messages or id
in auxiliary models. Seller groups excluded from each auxiliary fold.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for p in ['p99_work','p100_work','p101_work','p102_work']:sys.path.insert(0,str(ROOT/p))
from structural import *
from market_features import matrix as market_matrix
from features import economic_design
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy import sparse
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from calibrate_hedonic import get_hed,compact
from anchorcal import offset_fit
from residual import smooth_lad
def aux(tr,q):
    A,B,cat=market_matrix(tr,q);p=normalize(tr);pq=normalize(q)
    # fit price model only from non-price observable variables.
    out=[]
    for mode in ['full','nokm','static']:
        if mode=='full':j=np.arange(A.shape[1])
        elif mode=='nokm':j=np.r_[0,4:A.shape[1]]
        else:j=np.r_[0:9,19:A.shape[1]] # no seller/presentation variables
        x=A[:,j];v=B[:,j];cc=np.array(cat)[j].tolist()
        preds=[]
        for tau in [.12,.30,.5,.70,.88]:
            m=HistGradientBoostingRegressor(loss='quantile',quantile=tau,max_iter=160,max_leaf_nodes=27,min_samples_leaf=25,l2_regularization=10,learning_rate=.065,categorical_features=cc,random_state=103).fit(x,p)
            preds.append(m.predict(v))
        f=np.sort(np.column_stack(preds),axis=1)
        wid=np.maximum(f[:,-1]-f[:,0],.10)
        out.append(np.c_[pq[:,None]-f,wid,(pq-f[:,2])/wid,np.array([np.interp(pp,z,[.12,.30,.5,.70,.88],left=0,right=1) for pp,z in zip(pq,f)])])
    # text-aware hedonic ridge, contextual feature interactions and trim tokens.
    a,b=economic_design(tr,q)
    text=lambda d:(d.make.fillna('')+' '+d.model.fillna('')+' '+d.version.fillna('')).astype(str)
    vec=TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),min_df=2,max_features=25000,sublinear_tf=True)
    at=sparse.hstack([a,5*vec.fit_transform(text(tr))],format='csr');bt=sparse.hstack([b,5*vec.transform(text(q))],format='csr')
    r=[]
    for al in [2.,8.,25.]:
        pp=Ridge(alpha=al,solver='lsqr').fit(at,p).predict(bt);r.append(pq-pp)
    out.append(np.column_stack(r))
    # age-/price-conditioned odometer proxy; the target itself is removed
    # from the input, including the missingness flag and annual odometer.
    j=np.r_[0,4:A.shape[1]];x=np.c_[A[:,j],p];v=np.c_[B[:,j],pq];cc=np.array(cat)[j].tolist()+[False]
    obs=tr.km.notna().to_numpy();y=np.log1p(tr.km.to_numpy(float)[obs])
    pp=[]
    for tau in [.15,.5,.85]:
        est=HistGradientBoostingRegressor(loss='quantile',quantile=tau,max_iter=150,max_leaf_nodes=19,min_samples_leaf=25,l2_regularization=10,learning_rate=.065,categorical_features=cc,random_state=103).fit(x[obs],y)
        pp.append(est.predict(v))
    z=np.sort(np.column_stack(pp),axis=1)
    out.append(np.c_[z,z[:,2]-z[:,0],np.log1p(q.km.to_numpy(float))-z[:,1]])
    return np.column_stack(out)
def build_all():
    tr=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c not in ['id','discount','n_messages'])
    q=pd.read_csv(ROOT/'artifacts/data/test.csv',usecols=lambda c:c not in ['id','discount','n_messages'])
    d=pd.concat([tr,q],ignore_index=True);A=None;t=time.time()
    for a,b in GroupKFold(5).split(d,groups=d.seller_id):
        assert not set(d.iloc[a].seller_id)&set(d.iloc[b].seller_id)
        z=aux(d.iloc[a],d.iloc[b])
        if A is None:A=np.zeros((len(d),z.shape[1]))
        A[b]=z
        print('aux crossfit',len(a),len(b),'full HGB price median abs log error',np.nanmean(abs(z[:,2])),round(time.time()-t,1),flush=True)
    np.savez_compressed(ROOT/'p103_work/market_manifold_all.npz',train=A[:len(tr)],test=A[len(tr):])
def run(job):
    s,f=job;t=time.time();d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv]
    H,Hq=get_hed(s,f,it,iv);E,Eq=compact(H,M),compact(Hq,Mq)
    z=np.load(ROOT/f'p100_work/pressure_features_{s}_{f}.npz');assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv);F,Fq=z['F'],z['Fq']
    z=np.load(ROOT/f'p101_work/anchorcal_ref_{s}_{f}.npz');assert np.array_equal(z['it'],it);pr=z['p100']
    z=np.load(ROOT/'p103_work/market_manifold_all.npz');A,B=z['train'][it],z['train'][iv]
    z=np.load(ROOT/'p103_work/market_all_graph.npz');G,Gq=z['train'][it],z['train'][iv]
    ref=pd.read_csv(ROOT/f'deliverables/P100/oof_{s}.csv').set_index('idx').loc[iv];assert np.array_equal(ref.id,q.id)
    X=np.c_[C[:,:37],M,E,F];V=np.c_[D[:,:37],Mq,Eq,Fq];y=tr.discount.to_numpy();pq=ref.P100.to_numpy();out={}
    for key,a,b in [('hedonic',A,B),('graph_hedonic',np.c_[G,A],np.c_[Gq,B]),('graph_no_mileage',np.c_[G[:,:25],G[:,75:100],A[:,8:16]],np.c_[Gq[:,:25],Gq[:,75:100],B[:,8:16]])]:
        for kind in ['relative','tail']:
            out[key+'_lad_'+kind]=smooth_lad(np.c_[X,a],y,pr,np.c_[V,b],pq,kind,.10,1.)
        out[key+'_cdf']=offset_fit(np.c_[X,a],np.c_[V,b],C,D,y,pr,pq,'atom',.06,True)
    res=pd.DataFrame(dict(idx=iv,fold=f,y=q.discount.to_numpy(),P100=pq,**out));res.to_csv(ROOT/f'p103_work/manifold_{s}_{f}.csv',index=False)
    print(s,f,round(time.time()-t,1),sorted((abs(res.y-(.8*res.P100+.2*z)).mean(),k) for k,z in out.items())[:5],flush=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--build-only',action='store_true');a=p.parse_args()
    if not (ROOT/'p103_work/market_manifold_all.npz').exists():build_all()
    if not a.build_only:
        jobs=[(s,f) for s in SEEDS for f in range(1,6)]
        with ProcessPoolExecutor(max_workers=4) as ex:list(ex.map(run,jobs))
