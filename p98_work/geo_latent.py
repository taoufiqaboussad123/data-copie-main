"""Reference-only latent spatial regime profile.
Class-density ratios, adaptive hotspots and joint penalized location classifier.
No identifier as predictor; private sellers are unique, same sellers excluded in local KDE.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'deliverables/P96'))
import numpy as np,pandas as pd
from scipy.spatial.distance import cdist
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingClassifier
from market_features import normalize
from concurrent.futures import ProcessPoolExecutor
from scipy.special import expit,logit

def features(tr,q):
    q=q.copy();q['discount']=np.nan
    assert not set(tr.id)&set(q.id)
    y=tr.discount.to_numpy(float);xy=tr[['lat','lon']].to_numpy();xq=q[['lat','lon']].to_numpy()
    ct=tr.city.to_numpy();cq=q.city.to_numpy()
    private=tr.seller_type.eq('private').to_numpy();flex=tr.price_firm.eq(0).to_numpy()
    seller=tr.seller_id.to_numpy();qseller=q.seller_id.to_numpy()
    raw=tr[['reg_year','engine_l','fiscal_power','n_photos','desc_length','title_length','first_owner','phone_verified']].to_numpy(float)
    rawq=q[['reg_year','engine_l','fiscal_power','n_photos','desc_length','title_length','first_owner','phone_verified']].to_numpy(float)
    age=2019-tr.reg_year.to_numpy();aq=2019-q.reg_year.to_numpy()
    price=normalize(tr);pq=normalize(q);mk=tr.km.isna().to_numpy();mq=q.km.isna().to_numpy()
    G=np.zeros((len(q),32));basis=[];bq=[]
    for c in np.unique(ct):
        a=np.flatnonzero(ct==c);b=np.flatnonzero(cq==c)
        if not len(b):continue
        # Unsupervised within-city location RBF basis; data support in every city.
        mu=xy[a].mean(0);X=(xy[a]-mu)/.025;V=(xq[b]-mu)/.025
        km=KMeans(n_clusters=min(14,max(4,len(a)//22)),n_init=3,random_state=98).fit(X)
        rt=cdist(X,km.cluster_centers_,'sqeuclidean');rq=cdist(V,km.cluster_centers_,'sqeuclidean')
        for bw in [.45,1.,2.]:
            cols=np.zeros((len(tr),rt.shape[1]));cols[a]=np.exp(-rt/(2*bw**2))
            vcols=np.zeros((len(q),rt.shape[1]));vcols[b]=np.exp(-rq/(2*bw**2))
            basis.append(cols);bq.append(vcols)
        # GMM class density ratio and adaptive local evidence for low concessions.
        for mode in [0,1]:
            ii=a[flex[a]&(private[a]==(mode==0))]
            if mode==0:
                assert not(set(seller[ii])&set(qseller[b]))
            if len(ii)<12:continue
            same=qseller[b,None]==seller[ii][None,:]
            d=cdist(xq[b],xy[ii],'sqeuclidean');d[same]=np.inf
            low=(y[ii]<=.3);atom=y[ii]==.3;zero=y[ii]==0
            for j,bw in enumerate([.006,.014,.028]):
                W=np.exp(-d/(2*bw**2))
                # Exclude same seller even for fallback.
                allowed=~same;den=allowed.sum(1)
                pr=(allowed@low.astype(float))/np.maximum(1,den)
                tw=W*(.35+.65*np.exp(-abs(aq[b,None]-age[ii][None,:])/5-abs(pq[b,None]-price[ii][None,:])/.8-abs(mq[b,None].astype(float)-mk[ii][None,:].astype(float))))
                G[b,mode*16+j]=(W@low+3*pr)/(W.sum(1)+3)
                G[b,mode*16+3+j]=(tw@low+3*pr)/(tw.sum(1)+3)
            # Private-only GMM (no same-seller dependency). Dealer GMM skipped;
            # density features for dealers retain same-seller exclusions above.
            if mode==1:continue
            # Fit class-specific Gaussian mixtures in coordinate and joint economic space.
            co=(xy[ii]-mu)/.025;cv=(xq[b]-mu)/.025
            U=np.column_stack([co,age[ii]/6,price[ii]/.8,mk[ii]])
            V=np.column_stack([cv,aq[b]/6,pq[b]/.8,mq[b]])
            for k,(A,B) in enumerate([(co,cv),(U,V)]):
                for j,t in enumerate([low,atom]):
                    if np.sum(t)<8 or np.sum(~t)<8:continue
                    scores=[]
                    for h in [1,2]:
                        ps=[]
                        for z in [t,~t]:
                            model=GaussianMixture(n_components=h if z.sum()>=20 else 1,covariance_type='full',
                                    reg_covar=.06 if k else .025,n_init=2,random_state=98).fit(A[z])
                            ps.append(model.score_samples(B))
                        v=expit(np.clip(ps[0]-ps[1]+logit(np.clip(t.mean(),.02,.98)),-12,12))
                        G[b,6+k*4+j*2+h-1]=v
        G[b,30]=np.linalg.norm((xq[b]-mu)/.025,axis=1)
        G[b,31]=np.log1p(np.min(rq,axis=1))
    # Additive logistic with spatial RBF effects and partial group-specific interactions.
    org=tr[['make','body_type','fuel','gearbox','origin','service_history','seller_type','city']].fillna('NA').astype(str)
    oq=q[org.columns].fillna('NA').astype(str)
    enc=OneHotEncoder(min_frequency=10,handle_unknown='ignore',sparse_output=False);o=enc.fit_transform(org);v=enc.transform(oq)
    def xx(d,raw):
        return np.column_stack([raw,normalize(d),np.log1p(d.km),np.log1p(d.seller_n_ads),d.price_firm,d.km.isna(),d.seller_type.eq('dealer')])
    imp=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)
    a=imp.fit_transform(xx(tr,raw));b=imp.transform(xx(q,rawq));ss=StandardScaler().fit(a);a=np.clip(ss.transform(a),-4,4);b=np.clip(ss.transform(b),-4,4)
    R=np.column_stack(basis) if basis else np.empty((len(tr),0));S=np.column_stack(bq) if bq else np.empty((len(q),0))
    pa=private.astype(float);pb=q.seller_type.eq('private').to_numpy(float)
    A=np.column_stack([a,o,2*R,R*pa[:,None],R*mk[:,None]]);B=np.column_stack([b,v,2*S,S*pb[:,None],S*mq[:,None]])
    probs=[]
    for t in [y==0,y<=.3,y==.3,y>10]:
        for w in [1.,3.]:
            weight=np.where(private&flex,w,1.)
            m=LogisticRegression(C=.4,max_iter=400).fit(A,t,sample_weight=weight)
            probs.append(m.predict_proba(B)[:,1])
    # Conditional atom among positive private, strongly spatial.
    i=(y>0)&private&flex
    for lam in [.3,1.]:
        m=LogisticRegression(C=lam,max_iter=400).fit(A[i],y[i]==.3)
        probs.append(m.predict_proba(B)[:,1])
    return np.column_stack([G,*probs])

def run(job):
    s,f,k,it,iv,test=job;d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    q=pd.read_csv(ROOT/'artifacts/data/test.csv',usecols=lambda c:c!='n_messages') if test else d.iloc[iv]
    path=(ROOT/f'p98_work/test_geo_{k}.npz') if s==0 else ROOT/f'p98_work/geo_{s}_{f}_{k}.npz'
    if path.exists():return
    G=features(d.iloc[it],q);np.savez_compressed(path,it=it,iv=iv,id=q.id.to_numpy(str),G=G)
    print('geo',s,f,k,flush=True)
if __name__=='__main__':
    jj=[]
    for s in [84471613,84471614]:
        for f in range(1,6):
            for k in range(5):
                with np.load(ROOT/f'p95_work/features_{s}_{f}_{k}.npz') as a:jj.append((s,f,k,a['it'].copy(),a['iv'].copy(),False))
    for k in range(5):
        with np.load(ROOT/f'p95_work/testfeatures_{k}.npz') as a:jj.append((0,0,k,a['it'].copy(),a['iv'].copy(),k==4))
    with ProcessPoolExecutor(max_workers=4) as ex:list(ex.map(run,jj))
