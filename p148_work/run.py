"""Cross-fitted conditional equipment/completeness surprise, with matched raw ablation."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,importlib.util,json,time
R=Path(__file__).resolve().parents[1];D=R/'p148_work'
def load(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
p=load('p116',R/'p116_work/run.py')
project=load('p147',R/'p147_work/run.py').project
import response_cal as cal
import numpy as np,pandas as pd
from scipy.sparse import csr_matrix,hstack
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from concurrent.futures import ProcessPoolExecutor
MISS=['km','version','color','body_type','fuel','seats','doors','service_history']
CATS=['make','model','version','body_type','fuel','gearbox','origin']
def rawtargets(d,opts):
    return np.c_[d[opts].to_numpy(float),d[MISS].isna().to_numpy(float),d.n_photos/10,np.log1p(d.desc_length)/7,d.title_length/70,d.phone_verified,d.first_owner,d.service_history.eq('oui')]
def design(t,q):
    def raw(d):
        age=2019-d.reg_year.to_numpy(float);pr=d.price_mad.to_numpy(float)
        return np.c_[age,np.log1p(d.km),np.log1p(d.km/np.maximum(age,1)),np.log(np.maximum(1,np.where(pr<1000,pr*1000,pr))),np.where(d.engine_l>10,d.engine_l/1000,d.engine_l),d.fiscal_power,d.seats,d.doors,d.seller_type.eq('dealer'),d.price_firm,np.log1p(d.seller_n_ads),d.seller_since_months]
    def cate(d):
        c=d[CATS].fillna('NA').astype(str).copy()
        c['model']=c.make+'|'+c.model
        c['version']=c.make+'|'+c.version
        # coarse age and engine classes cross with make and body, not identity.
        c['make_age']=c.make+'|'+((2019-d.reg_year)//4).astype(str)
        c['body_age']=c.body_type+'|'+((2019-d.reg_year)//4).astype(str)
        return c
    a,b=raw(t),raw(q);imp=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True);a=imp.fit_transform(a);b=imp.transform(b)
    scl=StandardScaler().fit(a);a=np.clip(scl.transform(a),-4,4);b=np.clip(scl.transform(b),-4,4)
    enc=OneHotEncoder(handle_unknown='infrequent_if_exist',min_frequency=5,max_categories=160,sparse_output=True,dtype=np.float64).fit(cate(t))
    def combine(x,c):
        return hstack([csr_matrix(np.c_[x,.5*np.maximum(x,0),.5*np.minimum(x,0)]), 2*enc.transform(c)],format='csr')
    return combine(a,cate(t)),combine(b,cate(q))
def pred(t,q,opts):
    a,b=design(t,q);y=rawtargets(t,opts)
    m=Ridge(alpha=15.,solver='lsqr',tol=1e-6).fit(a,y)
    return np.clip(m.predict(b),.001,.999)
def profile(t,q):
    opts=[k for k in t if k.startswith('opt_')];n=len(opts)
    T=rawtargets(t,opts);V=rawtargets(q,opts)
    P=np.full(T.shape,np.nan);seen=np.zeros(len(t),bool);reg=[]
    for a,b in GroupKFold(3,shuffle=True,random_state=148).split(t,groups=t.seller_id):
        assert not set(t.iloc[a].seller_id)&set(t.iloc[b].seller_id) and not seen[b].any()
        P[b]=pred(t.iloc[a],t.iloc[b],opts);seen[b]=True;reg.append({'train_idx':t.index[a].tolist(),'valid_idx':t.index[b].tolist()})
    Q=pred(t,q,opts);assert seen.all() and np.isfinite(P).all()
    def transform(T,V,P,Q):
        E=T-P;F=V-Q;pca=PCA(n_components=4,random_state=148).fit(E)
        def feat(T,P,E):
            return np.c_[P.mean(1),E.mean(1),abs(E).mean(1),(E*E).mean(1),-(T*np.log(P)+(1-T)*np.log1p(-P)).mean(1),pca.transform(E)]
        return feat(T,P,E),feat(V,Q,F)
    ah,bh=transform(T[:,:n],V[:,:n],P[:,:n],Q[:,:n]);al,bl=transform(T[:,n:],V[:,n:],P[:,n:],Q[:,n:])
    return T,V,np.c_[ah,al],np.c_[bh,bl],{'registry':reg,'equipment_rmse':float(np.sqrt(np.mean((T[:,:n]-P[:,:n])**2))),'equipment_constant_rmse':float(np.sqrt(np.mean((T[:,:n]-T[:,:n].mean(0))**2))),'report_rmse':float(np.sqrt(np.mean((T[:,n:]-P[:,n:])**2)))}
def fit(A,B,F,G,y):
    X=p.expand(A,F,p.CUT)
    Y=(y[:,None]<=p.CUT[None,:]+1e-10).astype(np.int8)
    widths=np.r_[np.diff(p.CUT),2.]
    w=(widths[None,:]*(.30+np.exp(-((F-.5)/.28)**2))).ravel();w=w/w.mean()
    m=HistGradientBoostingClassifier(max_iter=180,max_leaf_nodes=15,max_depth=4,min_samples_leaf=200,learning_rate=.055,l2_regularization=15,monotonic_cst=[0]*(X.shape[1]-2)+[1,1],early_stopping=False,random_state=116)
    m.fit(X,Y.ravel(),sample_weight=w)
    Z=np.concatenate([m.predict_proba(p.expand(a,b,cal.GRID))[:,1].reshape(len(a),len(cal.GRID)) for a,b in zip(np.array_split(B,16),np.array_split(G,16))])
    Z[:,-1]=1.;assert (np.diff(Z,axis=1)>=-1e-8).all()
    return Z
def run(f):
    t0=time.time()
    it,iv,zi,zq,ext=cal.read_archive(f);d=pd.read_csv(R/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages');t,q=d.iloc[it],d.iloc[iv]
    assert not set(t.seller_id)&set(q.seller_id)
    A,B=cal.contextual(t,q,zi,zq);F=cal.grid_fast(*cal.knots(zi,ext['levels']),p.CUT);G=ext['F_raw']
    raw,rawq,prof,profq,meta=profile(t,q)
    def scaled(a,b):
        s=StandardScaler().fit(a);return np.clip(s.transform(a),-4,4),np.clip(s.transform(b),-4,4)
    raw,rawq=scaled(raw,rawq);prof,profq=scaled(prof,profq)
    def read(path,key):
        with np.load(R/path) as z:
            assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv)
            return z[key].astype(float)
    base=read(f'p116_work/cdf_{f}.npz','F');champ=read(f'p133_work/cdf_{f}.npz','regime_cdf');C=read(f'p106_work/group_cdf_{f}.npz','pool_control')
    a=pd.read_csv(R/f'p133_work/group_{f}.csv');assert np.array_equal(a.idx,iv) and np.array_equal(a.id,q.id) and np.allclose(a.y,q.discount)
    dct={}
    # Matched ablation: raw extra features both arms, only residual profile differs.
    for k,X,Z in [('raw',np.c_[A,raw],np.c_[B,rawq]),('profile',np.c_[A,raw,prof],np.c_[B,rawq,profq])]:
        H=fit(X,Z,F,G,t.discount.to_numpy())
        T=project(np.clip(champ+(H-base),0,1),cal.GRID)
        for n,V in [(k+'_pool',.5*(H+C)),(k+'_transfer',.5*(T+C)),(k+'_half',.25*(T+champ)+.5*C)]:
            dct[n]=V;a[n]=cal.median(V)
    a.to_csv(D/f'group_{f}.csv',index=False)
    np.savez_compressed(D/f'cdf_{f}.npz',it=it,iv=iv,grid=cal.GRID,**{k:v.astype('float32') for k,v in dct.items()})
    np.savez_compressed(D/f'features_{f}.npz',it=it,iv=iv,raw=raw,rawq=rawq,profile=prof,profileq=profq)
    meta['seconds']=time.time()-t0;(D/f'fit_{f}.json').write_text(json.dumps(meta,indent=2))
    print(f,round(meta['seconds'],1),{k:meta[k] for k in ('equipment_rmse','equipment_constant_rmse','report_rmse')},{k:float(abs(a.y-a[k]).mean()) for k in ['nonlinear_pool','adaptive_regime_pool',*dct]},flush=True)
if __name__=='__main__':
    fs=[int(x) for x in sys.argv[1:]] or [1,3]
    with ProcessPoolExecutor(max_workers=min(2,len(fs))) as ex:list(ex.map(run,fs))
