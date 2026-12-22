"""New target-free hierarchical hedonic Gaussian-kernel model.
Fit on reference ads only; price and net price modeled with shared covariance.
"""
from structural import *
from scipy.linalg import cho_factor,cho_solve
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize as norm
from scipy.sparse import hstack
from scipy.spatial.distance import cdist

def numeric(d):
    age=2019-d.reg_year.to_numpy(float);km=d.km.to_numpy(float);e=np.where(d.engine_l>10,d.engine_l/1000,d.engine_l)
    v=d.version.fillna('');hp=pd.to_numeric(v.str.extract(r'(?i)(\d{2,3})\s*(?:bhp|hp|ch|cv)\b')[0],errors='coerce')
    opt=d[[c for c in d if c.startswith('opt_')]].to_numpy(float)
    return np.column_stack([age/5,np.log1p(age),np.log1p(km)/3,km/150000,np.log1p(km/np.maximum(age,1))/3,e,d.fiscal_power/4,
        d.seats,d.doors,hp/70,opt.sum(1)/4,d.first_owner,d.service_history.eq('oui'),d.service_history.eq('non'),d.price_firm,d.seller_type.eq('dealer'),
        d.km.isna(),d.version.isna(),d.n_photos/4,np.log1p(d.desc_length)/2])
def gram(tr,q):
    d=pd.concat([tr,q],ignore_index=True);n=len(tr);N=len(d)
    A=numeric(d);im=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True);im.fit(A[:n]);A=im.transform(A)
    # fit scales on reference only; preserve natural distance scale
    S=StandardScaler().fit(A[:n]);Z=np.clip(S.transform(A),-4,4)
    car=d[['make','model','body_type','gearbox','fuel','origin']].fillna('NA').astype(str)
    make=car.make.to_numpy();model=(car.make+'|'+car.model).to_numpy()
    tf=TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),min_df=2,max_features=16000,sublinear_tf=True)
    txt=(car.make+' '+car.model+' '+d.version.fillna('')).astype(str);tf.fit(txt.iloc[:n]);T=tf.transform(txt)
    # raw normalized dot product and text ngram kernel
    sim=(T@T[:n].T).toarray().astype(np.float32)
    eqmake=(make[:,None]==make[None,:n]).astype(np.float32);eqmodel=(model[:,None]==model[None,:n]).astype(np.float32)
    ef=(car.fuel.to_numpy()[:,None]==car.fuel.to_numpy()[None,:n]).astype(np.float32)
    eb=(car.body_type.to_numpy()[:,None]==car.body_type.to_numpy()[None,:n]).astype(np.float32)
    eg=(car.gearbox.to_numpy()[:,None]==car.gearbox.to_numpy()[None,:n]).astype(np.float32)
    # common market curve and model-specific depreciation. Distances don't use price.
    dep=np.exp(-cdist(Z[:,:5],Z[:n,:5],'sqeuclidean')/6).astype(np.float32)
    tech=np.exp(-cdist(Z[:,5:11],Z[:n,5:11],'sqeuclidean')/9).astype(np.float32)
    info=np.exp(-cdist(Z[:,11:],Z[:n,11:],'sqeuclidean')/20).astype(np.float32)
    # kernel family with partial pooling of exact model and textual neighbors
    lin=(Z@Z[:n].T / Z.shape[1]).astype(np.float32)
    broad=.45*lin+.60*dep+.45*tech+.25*dep*tech+.14*ef+.10*eb+.10*eg+.08*info
    K1=broad+.32*eqmake+.65*eqmodel+.32*sim+.45*eqmodel*dep+.18*eqmake*dep+.16*sim*tech
    K2=broad+.40*eqmake+1.2*eqmodel+.70*sim+.8*eqmodel*dep+.25*eqmake*dep+.4*sim*tech
    K3=broad+.18*eqmake+.30*eqmodel+.25*sim+.2*eqmodel*dep+.15*sim*tech
    return [K1,K2,K3],Z
def fit_market(tr,q):
    n=len(tr);K,Z=gram(tr,q);p=normalize(tr);pq=normalize(q);y=tr.discount.to_numpy()
    # net price, known mileage, severity feature. kernel conditioned on observable features only.
    net=p+np.log1p(-y/100)
    res=[]
    for h,M in enumerate(K):
        for alpha in [.05,.15,.40]:
            a=np.asarray(M[:n],dtype=np.float64);b=M[n:].astype(float)
            # robust model common factor: predict observed price and realized net simultaneously.
            Y=np.c_[p,net];mu=Y.mean(0);a.flat[::n+1]+=alpha
            L=cho_factor(a,overwrite_a=True,check_finite=False)
            coef=cho_solve(L,Y-mu,check_finite=False);pred=b@coef+mu
            res.extend([pq-pred[:,0],pq-pred[:,1],pred[:,0]-pred[:,1],pred[:,0]])
    # Conditional price prediction if mileage is missing: use observed price to infer
    # mileage posterior from GP predictive joint price & mileage on known odometers.
    km=tr.km.to_numpy(float);obs=np.flatnonzero(np.isfinite(km));k=K[0];a=k[np.ix_(obs,obs)].astype(float)
    b=k[n:,obs].astype(float);a.flat[::len(obs)+1]+=.15
    target=np.c_[p[obs],np.log1p(km[obs])];mu=target.mean(0)
    coef=cho_solve(cho_factor(a,overwrite_a=True,check_finite=False),target-mu,check_finite=False)
    pred=b@coef+mu
    res.extend([pq-pred[:,0],pred[:,1],np.log1p(q.km.to_numpy())-pred[:,1]])
    return np.column_stack(res)
def run_block(job):
    s,f,k,it,iv,test=job
    d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    q=pd.read_csv(ROOT/'artifacts/data/test.csv',usecols=lambda c:c!='n_messages') if test else d.iloc[iv]
    out=ROOT/(f'p99_work/test_hedonic_{k}.npz' if s==0 else f'p99_work/hedonic_{s}_{f}_{k}.npz')
    if out.exists():return
    H=fit_market(d.iloc[it],q);np.savez_compressed(out,it=it,iv=iv,id=q.id.to_numpy(str),H=H)
    print('hedonic',s,f,k,'price MAE min',min(abs(H[:,j]).mean() for j in range(0,36,4)),flush=True)
if __name__=='__main__':
    jj=[]
    for s in SEEDS:
        for f in range(1,6):
            for k in range(5):
                with np.load(ROOT/f'p95_work/features_{s}_{f}_{k}.npz') as a:jj.append((s,f,k,a['it'].copy(),a['iv'].copy(),False))
    for k in range(5):
        with np.load(ROOT/f'p95_work/testfeatures_{k}.npz') as a:jj.append((0,0,k,a['it'].copy(),a['iv'].copy(),k==4))
    with ProcessPoolExecutor(max_workers=4) as ex:list(ex.map(run_block,jj))
