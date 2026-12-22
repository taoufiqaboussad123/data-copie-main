"""P105. Fold-specific market time competition and stagewise direct LAD.
All query targets excluded from fitting. P104 reference anchor is approximate,
not exact nested P104. Base I/T scored separately. Independent raw market model
is an additional control, not anchored to inherited supervised covariates."""
import os,sys,time,argparse
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for p0 in ['p99_work','p100_work','p101_work','p102_work','p103_work','p104_work']:sys.path.insert(0,str(ROOT/p0))
from structural import *
from calibrate_hedonic import get_hed,compact
from risk_gate import base_features,gate
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from temporal import features
from residual import smooth_lad
from anchorcal import offset_fit

def prox(tr,U,p,E):
    # P104 forest branch cannot be exactly reconstructed from historical caches.
    # risk gates for other two branches are learned disjointly within reference.
    q=tr.reset_index(drop=True);out=p.copy()
    for a,b in GroupKFold(4).split(q,groups=q.seller_id):
        x,z=q.iloc[a],q.iloc[b];f=z.price_firm.eq(1).to_numpy();de=z.seller_type.eq('dealer').to_numpy();m=z.km.isna().to_numpy();old=(2019-z.reg_year>=12).to_numpy()
        # Recreate only selected ridge/tree action scoring, with same preprocessing.
        def prep(u,pr,e):return np.c_[u,pr,np.log1p(pr),e-pr[:,None],np.std(e,axis=1),np.ptp(e,axis=1)]
        im=SimpleImputer(strategy='median',keep_empty_features=True,add_indicator=True)
        A=im.fit_transform(prep(U[a],p[a],E[a]));B=im.transform(prep(U[b],p[b],E[b]))
        sc=StandardScaler().fit(A);A=np.clip(sc.transform(A),-4,4);B=np.clip(sc.transform(B),-4,4)
        yy=x.discount.to_numpy();dp=E[a]-p[a,None];dq=E[b]-p[b,None]
        moves=np.c_[dp,.35*dp,.65*dp];mv=np.c_[dq,.35*dq,.65*dq]
        norm=(abs(yy-p[a])[:,None]-abs(yy[:,None]-p[a,None]-moves))/np.maximum(abs(moves),.1)
        for kind,pen,mask in [('ridge',.08,old&~m),('tree',.16,m&de&~f)]:
            score=[]
            for j in range(moves.shape[1]):
                mod=Ridge(alpha=150) if kind=='ridge' else DecisionTreeRegressor(max_depth=3,min_samples_leaf=100,random_state=104)
                mod.fit(A,norm[:,j],sample_weight=np.minimum(abs(moves[:,j]),4)+.1);score.append(mod.predict(B))
            rank=(np.array(score).T-pen)*abs(mv);k=rank.argmax(1);ix=np.arange(len(b))
            delta=np.where(rank[ix,k]>0,mv[ix,k],0)
            out[b]+=mask*.5*delta
    return np.maximum(0,out)

def med(v,w):
    i=np.argsort(v);return v[i[np.searchsorted(np.cumsum(w[i]),.5*w.sum(),side='left')]]

def boost(A,B,y,p,pq,kind,depth,seed):
    # Piecewise original-MAE minimization: splits target a clipped sign-gradient;
    # exact leaf updates by weighted median residual on original target scale.
    # Relative steps can respect severity heteroskedasticity.
    im=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)
    A=im.fit_transform(A);B=im.transform(B)
    A=np.c_[A,p,np.log1p(p)];B=np.c_[B,pq,np.log1p(pq)]
    sc=1+.38*p if kind=='relative' else np.ones(len(p))
    sq=1+.38*pq if kind=='relative' else np.ones(len(pq))
    pred=p.copy();query=pq.copy();rng=np.random.default_rng(seed);out={}
    for k in range(60):
        idx=rng.choice(len(y),size=int(.80*len(y)),replace=False)
        feat=rng.choice(A.shape[1],max(10,int(.70*A.shape[1])),replace=False)
        residual=(y-pred)/sc
        grad=np.clip(residual/.65,-1,1)
        tree=DecisionTreeRegressor(max_depth=depth,min_samples_leaf=90 if depth==2 else 65,max_features=None,random_state=seed+k)
        tree.fit(A[idx][:,feat],grad[idx],sample_weight=np.sqrt(sc[idx]))
        li=tree.apply(A[:,feat]);lq=tree.apply(B[:,feat]);delta=np.zeros(len(pred));dq=np.zeros(len(query))
        for l in np.unique(li):
            z=idx[li[idx]==l];w=sc[z];v=med(residual[z],w)
            v=np.clip(v,-2.5 if kind=='absolute' else -.65,2.5 if kind=='absolute' else .65)
            v*=len(z)/(len(z)+80)
            delta[li==l]=v;dq[lq==l]=v
        pred=np.maximum(0,pred+.12*sc*delta);query=np.maximum(0,query+.12*sq*dq)
        if k+1 in [12,30,60]:out[str(k+1)]=query.copy()
    return out

def predict(tr,q,C,D,M,Mq,H,Hq,F,Fq,G,Gq,A,B,p,E,pI,pT,R,S):
    X,V,U,W=base_features(tr,q,C,D,M,Mq,H,Hq,F,Fq,G,Gq,A,B)
    pr=prox(tr,U,p,E);y=tr.discount.to_numpy()
    print('proxy improvement',float(abs(y-p).mean()-abs(y-pr).mean()),flush=True)
    raw,rawq,ca,cb=raw_design(tr,q);raw=np.c_[raw,ca,tr[['lat','lon']]];rawq=np.c_[rawq,cb,q[['lat','lon']]]
    # Small feature set to let trees find dimensions without redundant features.
    compactX=np.c_[raw,C[:,:37],M[:,:15],G[:,[0,1,2,3,4,5,25,26,27,28,29,30,50,51,52,53,54,55,75,76,77,78]],A[:,:15]]
    compactV=np.c_[rawq,D[:,:37],Mq[:,:15],Gq[:,[0,1,2,3,4,5,25,26,27,28,29,30,50,51,52,53,54,55,75,76,77,78]],B[:,:15]]
    result={}
    for mode,pq in [('I',pI),('T',pT)]:
        for kind in ['relative','absolute']:
            for dep in [2,3]:
                for temporal in [False,True] if dep==2 else [True]:
                    a,b=(np.c_[compactX,R],np.c_[compactV,S]) if temporal else (compactX,compactV)
                    for n,z in boost(a,b,y,pr,pq,kind,dep,105).items():result[f'{mode}_boost_{kind}_{dep}_{int(temporal)}_{n}']=z
        for k in ['relative','tail']:
            result[f'{mode}_time_lad_{k}']=smooth_lad(np.c_[X,R],y,pr,np.c_[V,S],pq,k,.10,1.)
            result[f'{mode}_time_control_{k}']=smooth_lad(X,y,pr,V,pq,k,.10,1.)
        result[f'{mode}_time_cdf']=offset_fit(np.c_[X,R],np.c_[V,S],C,D,y,pr,pq,'atom',.06,True)
        result[f'{mode}_time_cdf_control']=offset_fit(X,V,C,D,y,pr,pq,'atom',.06,True)
    for has in [0,1]:
        a,b=(np.c_[raw,R],np.c_[rawq,S]) if has else (raw,rawq)
        for leaf in [9,21]:
            mod=HistGradientBoostingRegressor(loss='quantile',quantile=.5,max_iter=280,max_leaf_nodes=leaf,min_samples_leaf=24,l2_regularization=12,learning_rate=.05,random_state=105)
            mod.fit(a,y);result[f'raw_hgb_{has}_{leaf}']=np.maximum(0,mod.predict(b))
    return result

def run(job):
    s,f=job;t=time.time();d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv]
    H,Hq=get_hed(s,f,it,iv);z=np.load(ROOT/f'p100_work/pressure_features_{s}_{f}.npz');assert np.array_equal(z['it'],it);F,Fq=z['F'],z['Fq']
    z=np.load(ROOT/f'p104_work/aligned_ref_{s}_{f}.npz');assert np.array_equal(z['it'],it);pr=z['p103']
    z=np.load(ROOT/f'p103_work/graph_features_{s}_{f}.npz');assert np.array_equal(z['it'],it);G,Gq=z['G'],z['Gq']
    z=np.load(ROOT/f'p102_work/fingerprint_features_{s}_{f}.npz');assert np.array_equal(z['it'],it);A,B=z['A'],z['B']
    z=np.load(ROOT/f'p104_work/risk_ref_{s}_{f}.npz');assert np.array_equal(z['it'],it);E=z['E']
    ref=pd.read_csv(ROOT/f'deliverables/P104/oof_P104_{s}.csv').set_index('idx').loc[iv];assert np.array_equal(ref.id,q.id)
    fpath=ROOT/f'p105_work/time_{s}_{f}.npz'
    if fpath.exists():
        z=np.load(fpath);assert np.array_equal(z['it'],it);R,S=z['R'],z['S']
    else:
        R,S=features(tr,tr),features(tr,q);np.savez_compressed(fpath,it=it,iv=iv,R=R,S=S)
    print(s,f,'features',R.shape,'seconds',round(time.time()-t,1),flush=True)
    out=predict(tr,q,C,D,M,Mq,H,Hq,F,Fq,G,Gq,A,B,pr,E,ref.P103_P104.to_numpy(),ref.P103T_P104.to_numpy(),R,S)
    res=pd.DataFrame(dict(idx=iv,fold=f,id=q.id.to_numpy(),y=q.discount.to_numpy(),I=ref.P103_P104.to_numpy(),T=ref.P103T_P104.to_numpy(),**out))
    res.to_csv(ROOT/f'p105_work/result_{s}_{f}.csv',index=False)
    print(s,f,round(time.time()-t,1),sorted((float(abs(res.y-(res['T']+.3*(v-res['T']))).mean()),k) for k,v in out.items() if k.startswith('T_'))[:4],flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--pilot',action='store_true');a=parser.parse_args()
    jobs=[(s,f) for s in SEEDS for f in range(1,6)];jobs=[jobs[0],jobs[5]] if a.pilot else [j for j in jobs if not (ROOT/f'p105_work/result_{j[0]}_{j[1]}.csv').exists()]
    with ProcessPoolExecutor(max_workers=4) as ex:list(ex.map(run,jobs))
