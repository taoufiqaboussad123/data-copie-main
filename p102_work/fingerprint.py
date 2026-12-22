"""P102: test whether observed equipment co-occurrence/technical mismatches
identify hidden data quality / vehicle condition regimes. Only observable columns;
four group-disjoint internal folds for all feature fitting, no targets used in
fingerprint construction. P100 proxy not exact; outer labels score only."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for pth in ['p99_work','p100_work','p101_work']:sys.path.insert(0,str(ROOT/pth))
from structural import *
from calibrate_hedonic import get_hed,compact
from anchorcal import offset_fit
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge,LogisticRegression
from scipy.special import expit,logit
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold

def basic(t):
    v=t.version.fillna('').str.lower()
    model=t.model.fillna('').str.lower()
    en=t.engine_l.to_numpy(float);en=np.where(en>10,en/1000,en)
    spec=pd.to_numeric(v.str.extract(r'(?<![0-9])([0-9]\.[0-9]{1,2})(?![0-9])')[0],errors='coerce').to_numpy()
    hp=pd.to_numeric(v.str.extract(r'(\d{2,3})\s*(?:bhp|hp|ch|cv)\b')[0],errors='coerce').to_numpy()
    door=pd.to_numeric(v.str.extract(r'\b([2-6])d\b')[0],errors='coerce').to_numpy()
    cc=t[["make","model","body_type","gearbox","fuel","origin","city"]].fillna("NA").astype(str)
    age=2019-t.reg_year.to_numpy(float)
    raw=np.c_[age,en,t.seats,t.doors,hp,spec,door,np.log1p(t.km),normalize(t),t.seller_type.eq('dealer'),t.price_firm,t.version.isna()]
    offsets=np.c_[t.fiscal_power.to_numpy()-3.5*en,en-spec,t.doors.to_numpy()-door,t.title_length-(t.make.str.len()+t.model.str.len()).to_numpy(),v.str.len().to_numpy(),t.engine_l>10,
        np.abs(en-spec)>.15, (t.doors.to_numpy()!=door)&np.isfinite(door)]
    return raw,cc,offsets
def features(tr,q):
    A,cat,off=basic(tr);B,catq,offq=basic(q)
    # Conditional equipment under observable technology, price, age and context.
    enc=OneHotEncoder(min_frequency=6,handle_unknown='ignore',sparse_output=False)
    ca=enc.fit_transform(cat);cb=enc.transform(catq)
    im=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True);a=im.fit_transform(A);b=im.transform(B);sc=StandardScaler().fit(a);a=np.clip(sc.transform(a),-4,4);b=np.clip(sc.transform(b),-4,4)
    X=np.c_[a,ca*1.7,.7*np.maximum(a[:,:9],0),.7*np.maximum(-a[:,:9],0),.5*ca*a[:,0,None]]
    V=np.c_[b,cb*1.7,.7*np.maximum(b[:,:9],0),.7*np.maximum(-b[:,:9],0),.5*cb*b[:,0,None]]
    cols=[c for c in tr if c.startswith('opt_')]
    O=tr[cols].to_numpy(float);Q=q[cols].to_numpy(float)
    preds=[];predq=[]
    for j in range(O.shape[1]):
        m=LogisticRegression(C=.10,max_iter=140).fit(X,O[:,j])
        preds.append(m.predict_proba(X)[:,1]);predq.append(m.predict_proba(V)[:,1])
    P=np.clip(np.column_stack(preds),.03,.97);Pq=np.clip(np.column_stack(predq),.03,.97)
    R=(O-P)/np.sqrt(P*(1-P));Rq=(Q-Pq)/np.sqrt(Pq*(1-Pq))
    # PCA of standardized residual equipment (latent option bundles not raw sum)
    pca=PCA(n_components=5,random_state=102).fit(R)
    r=pca.transform(R);rq=pca.transform(Rq)
    # PCA signs are arbitrary per inner fold; align to the largest-magnitude
    # loading and retain invariants to permutation of close eigenvalues.
    sign=np.sign(pca.components_[np.arange(5),np.argmax(abs(pca.components_),axis=1)])
    rq*=sign;r*=sign
    # Conditional technical identity: same model/trim's attributes should agree.
    # Compare technical / missingness signatures to shrinkage reference frequencies.
    rel=[];D=q
    for groups in [['make','model'],['make','model','reg_year'],['make','model','version']]:
        S=tr.reset_index(drop=True);T=q.reset_index(drop=True)
        def keys(d):return d[groups].fillna('NA').astype(str).agg('|'.join,axis=1)
        K=keys(S);L=keys(T);count=K.value_counts()
        n=L.map(count).fillna(0).to_numpy(float);rel.append(np.log1p(n))
        en=np.where(S.engine_l>10,S.engine_l/1000,S.engine_l)
        eq=np.where(T.engine_l>10,T.engine_l/1000,T.engine_l)
        for val,vq in [(en,eq),(S.fiscal_power.to_numpy(),T.fiscal_power.to_numpy()),(S.seats.to_numpy(),T.seats.to_numpy()),(S.doors.to_numpy(),T.doors.to_numpy()),(S.reg_year.to_numpy(),T.reg_year.to_numpy())]:
            z=pd.Series(val).groupby(K.to_numpy()).median();base=L.map(z).to_numpy(float)
            rel.append(np.where(np.isfinite(base),vq-base,0)*n/(n+5))
        for c in ['fuel','gearbox','body_type']:
            k=K+'|'+S[c].fillna('NA');l=L+'|'+T[c].fillna('NA')
            f=l.map(k.value_counts()).fillna(0).to_numpy()
            rel.append((f+1)/(n+3))
    # Conditional fiscal-power errors, separating units, diesel etc.
    e=tr.fiscal_power.to_numpy(float);eq=q.fiscal_power.to_numpy(float)
    model=Ridge(alpha=10).fit(X,e);fp=eq-model.predict(V)
    nn=-np.mean(Q*np.log(Pq)+(1-Q)*np.log1p(-Pq),axis=1)
    rr=np.c_[Rq,Pq,rq,rq*rq, np.linalg.norm(Rq,axis=1),Rq.sum(1),nn,
             np.sum(Rq[:,:8]*Rq[:,:8],axis=1),np.sum(Rq[:,8:]*Rq[:,8:],axis=1),offq,fp,*rel]
    return rr

def crossfit(tr,q):
    A=None
    for a,b in GroupKFold(4).split(tr,groups=tr.seller_id):
        z=features(tr.iloc[a],tr.iloc[b])
        if A is None:A=np.zeros((len(tr),z.shape[1]))
        A[b]=z
    return A,features(tr,q)
def fit(tr,q,C,D,M,Mq,H,Hq,F,Fq,pr,pq,A,B):
    y=tr.discount.to_numpy();out={}
    E,Eq=compact(H,M),compact(Hq,Mq)
    X=np.c_[C[:,:37],M,E,F];V=np.c_[D[:,:37],Mq,Eq,Fq]
    # explicit ridge ablation keeping algorithm and P100 proxy identical
    from residual import smooth_lad
    for k,x,v in [('base',X,V),('equipment',np.c_[X,A[:,:47]],np.c_[V,B[:,:47]]),('fingerprint',np.c_[X,A],np.c_[V,B])]:
        for kind in ['tail','relative']:
            out[k+'_lad_'+kind]=smooth_lad(x,y,pr,v,pq,kind,.10,1.)
        out[k+'_cdf']=offset_fit(x,v,C,D,y,pr,pq,'atom',.06,True)
    return out
def run(job):
    s,f=job;t=time.time();d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv]
    H,Hq=get_hed(s,f,it,iv)
    z=np.load(ROOT/f'p100_work/pressure_features_{s}_{f}.npz');assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv);F,Fq=z['F'],z['Fq']
    z=np.load(ROOT/f'p101_work/anchorcal_ref_{s}_{f}.npz');assert np.array_equal(z['it'],it)
    ref=pd.read_csv(ROOT/f'deliverables/P100/oof_{s}.csv').set_index('idx').loc[iv];assert np.array_equal(q.id,ref.id)
    # Reset indexing to avoid accidental pandas label alignment inside feature builder.
    A,B=crossfit(tr.reset_index(drop=True),q.reset_index(drop=True))
    np.savez_compressed(ROOT/f'p102_work/fingerprint_features_{s}_{f}.npz',it=it,iv=iv,A=A,B=B)
    out=fit(tr,q,C,D,M,Mq,H,Hq,F,Fq,z['p100'],ref.P100.to_numpy(),A,B)
    res=pd.DataFrame(dict(idx=iv,fold=f,y=q.discount.to_numpy(),P100=ref.P100.to_numpy(),**out));res.to_csv(ROOT/f'p102_work/fingerprint_{s}_{f}.csv',index=False)
    print(s,f,round(time.time()-t,1),sorted((abs(res.y-(.75*res.P100+.25*v)).mean(),k) for k,v in out.items())[:5],flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as ex:list(ex.map(run,[(s,f) for s in SEEDS for f in range(1,6)]))
