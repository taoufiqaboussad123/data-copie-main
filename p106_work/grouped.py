"""New fixed seller-disjoint 5-fold evaluation, independent raw learner.
No historical supervised features. The comparison is WITHIN new split only:
P104's old OOF scores cannot be compared directly. Matched controls: raw
hurdle + market features vs adding unsupervised representation/inventory.
All feature fitting uses outer train covariates except optional T ablation.
"""
import os,sys,time,json
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for pth in ['p99_work','p100_work','p101_work','p102_work','p103_work','p104_work','p105_work']:sys.path.insert(0,str(ROOT/pth))
from structural import *
from market_graph import graph
from temporal import features as time_features
from representation import representation
from inventory import profile
from calibration import TAUS,GRID,from_quant,median
from tobit import cdf
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingRegressor,HistGradientBoostingClassifier
from sklearn.preprocessing import SplineTransformer

def raw(tr,q):
    a,b,ca,cb=raw_design(tr,q);_,_,g,h,xy,xq=geo_basis(tr,q)
    th=np.arange(6)*np.pi/6
    def p(x):return np.c_[x,x@np.c_[np.cos(th),np.sin(th)].T,(x*x).sum(1)]
    return np.c_[a,ca,g,p(xy),tr[['lat','lon']]],np.c_[b,cb,h,p(xq),q[['lat','lon']]]

def hgb(A,B,y):
    pm=[]
    for j in [0,.3]:
        m=HistGradientBoostingClassifier(max_iter=170,max_leaf_nodes=13,min_samples_leaf=22,l2_regularization=10,learning_rate=.05,random_state=106)
        m.fit(A,y<=j);pm.append(m.predict_proba(B)[:,1])
    q=[];i=y>.3
    for tau in TAUS:
        m=HistGradientBoostingRegressor(loss='quantile',quantile=tau,max_iter=140,max_leaf_nodes=11,min_samples_leaf=23,l2_regularization=12,learning_rate=.055,random_state=106)
        m.fit(A[i],y[i]);q.append(np.maximum(.301,m.predict(B)))
    return from_quant(pm[0],np.maximum(pm[0],pm[1]),np.maximum.accumulate(np.column_stack(q),axis=1),max(40,y.max()))

def param(A,B,y,tr,q):
    im=SimpleImputer(strategy='median',keep_empty_features=True,add_indicator=True);a=im.fit_transform(A);b=im.transform(B);sc=StandardScaler().fit(a);a=np.clip(sc.transform(a),-4,4);b=np.clip(sc.transform(b),-4,4)
    # nonlinear basis of key vehicle and listing dimensions, regime-varying
    # effects, city-specific smooth geographic surface (fixed reference fits).
    sel=[0,1,2,3,4,9,12,13,16,17,18,19,27]
    aa=a[:,sel];bb=b[:,sel]
    spline=SplineTransformer(n_knots=4,degree=2,include_bias=False);sa=spline.fit_transform(aa);sb=spline.transform(bb)
    _,_,_,_,x,z=geo_basis(tr,q)
    def space(d,xy,cities):
        xx,yy=xy.T
        v=np.c_[xx,yy,xx*yy,xx*xx,yy*yy,np.exp(-(xx*xx+yy*yy)/.9),np.exp(-((xx-1)**2+yy*yy)/.8),np.exp(-((xx+1)**2+yy*yy)/.8),np.exp(-(xx*xx+(yy-1)**2)/.8),np.exp(-(xx*xx+(yy+1)**2)/.8)]
        return np.column_stack([v*d.city.eq(c).to_numpy()[:,None] for c in cities])
    ga=space(tr,x,sorted(set(tr.city)));gb=space(q,z,sorted(set(tr.city)))
    def design(z,sp,g,d):
        r=np.c_[d.price_firm.eq(1),d.seller_type.eq('dealer'),d.km.isna()].astype(float)
        return np.c_[np.ones(len(z)),z,sp*.6,g*.8,*[z[:,:28]*r[:,j,None]*.6 for j in range(3)]]
    A0=design(a,sa,ga,tr);B0=design(b,sb,gb,q)
    p0=LogisticRegression(C=.08,max_iter=250,fit_intercept=False).fit(A0,y==0).predict_proba(B0)[:,1]
    c1=cdf(A0,B0,A0,B0,y,'raw',.025)
    c2=cdf(A0,B0,A0,B0,y,'asinh',.035)
    return np.column_stack([p0,p0[:,None]+(1-p0[:,None])*(.65*c1+.35*c2)])

def run(job):
    f,it,iv=job;t=time.time();d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    tr,q=d.iloc[it],d.iloc[iv];assert not set(tr.seller_id)&set(q.seller_id)
    y=tr.discount.to_numpy();rt=tr.drop(columns='discount');rq=q.drop(columns='discount')
    a,b=raw(rt,rq);g,h=graph(rt,rt),graph(rt,rq)
    a,b=np.c_[a,g],np.c_[b,h]
    # Static market features are allowed in both controls, representation
    # is the only change in the matched registered hurdle pair.
    AE,AEq=representation(rt,rq,seed=106,epochs=75)
    z=np.load(ROOT/'p106_work/features_all.npz');AT,ATq=z['AE'][it],z['AE'][iv];IT,ITq=z['Inv'][it],z['Inv'][iv]
    out={}
    # Independent full conditional CDF architecture, predictions and CDFs saved.
    basic=hgb(a,b,y)
    h_ae=hgb(np.c_[a,AE],np.c_[b,AEq],y)
    h_trans=hgb(np.c_[a,AT,IT],np.c_[b,ATq,ITq],y)
    # Censored structural model with matched baseline and new representation.
    p_base=param(a,b,y,rt,rq)
    p_ae=param(np.c_[a,AE],np.c_[b,AEq],y,rt,rq)
    models={'hurdle_control':basic,'hurdle_AE_I':h_ae,'hurdle_AE_inventory_T':h_trans,
            'censored_control':p_base,'censored_AE_I':p_ae,
            'pool_control':.5*(basic+p_base),'pool_AE_I':.5*(h_ae+p_ae),
            'pool_AE_T':.5*(h_trans+p_ae)}
    for k,v in models.items():out[k]=median(np.maximum.accumulate(v,axis=1))
    res=pd.DataFrame(dict(idx=iv,fold=f,id=q.id.to_numpy(),y=q.discount.to_numpy(),**out));res.to_csv(ROOT/f'p106_work/group_{f}.csv',index=False)
    np.savez_compressed(ROOT/f'p106_work/group_cdf_{f}.npz',it=it,iv=iv,grid=GRID,**{k:v.astype('float32') for k,v in models.items()})
    print('group',f,'n',len(iv),'seconds',round(time.time()-t,1),'maes',sorted((float(abs(res.y-v).mean()),k) for k,v in out.items()),flush=True)
if __name__=='__main__':
    d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages');jobs=[]
    for j,(it,iv) in enumerate(GroupKFold(5,shuffle=True,random_state=106).split(d,groups=d.seller_id),1):jobs.append((j,it,iv))
    # Freeze manifest before fitting.
    out=ROOT/'deliverables/P106/group_folds.json'
    manifest=[{'fold':j,'train_n':len(it),'valid_n':len(iv),'train_idx':it.tolist(),'valid_idx':iv.tolist()} for j,it,iv in jobs]
    if out.exists():assert json.loads(out.read_text())==manifest
    else:out.write_text(json.dumps(manifest))
    with ProcessPoolExecutor(max_workers=3) as ex:list(ex.map(run,[j for j in jobs if not (ROOT/f'p106_work/group_{j[0]}.csv').exists()]))
