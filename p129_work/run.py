"""P129 joint masked auxiliary reconstruction and supervised conditional CDF."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,importlib.util,json
R=Path(__file__).resolve().parents[1]
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
core=load('p114_core',R/'p114_work/run.py')
cal=load('p116_core',R/'p116_work/run.py')
import numpy as np,pandas as pd
from scipy.special import softmax,logsumexp
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from concurrent.futures import ProcessPoolExecutor
D=R/'p129_work';O=R/'deliverables/P129'
EDGES=np.array([0.,.3,1.,2.,3.,4.,5.,6.,8.,10.,12.,15.,18.,22.,27.,34.,45.])
K=len(EDGES);WIDTH=np.diff(EDGES)
SEEDS=[129,291]
def raw(d):
    assert not set(d.columns)&{'discount','id','seller_id','n_messages'}
    km=d.km.to_numpy(float);price=d.price_mad.to_numpy(float);p=np.where(price<1000,price*1000,price)
    age=2019-d.reg_year.to_numpy(float);eng=np.where(d.engine_l>10,d.engine_l/1000,d.engine_l)
    opt=d.filter(regex='^opt_').to_numpy(float);v=d.version.fillna('').astype(str)
    # No copies across semantic groups. Annual mileage omitted because age
    # and odometer belong to distinct reconstruction views.
    nums=[np.c_[age,eng,d.fiscal_power,d.seats,d.doors,v.str.len(),v.eq('')],
          np.c_[np.log1p(km),np.isnan(km),d.first_owner],
          np.c_[np.log(np.maximum(1,p)),price<1000,d.price_firm],
          np.c_[opt,opt.sum(1)],
          np.c_[d.lat,d.lon,d.post_month,np.sin(2*np.pi*d.ad_hour/24),np.cos(2*np.pi*d.ad_hour/24),np.sin(2*np.pi*d.ad_weekday/7),np.cos(2*np.pi*d.ad_weekday/7)],
          np.c_[np.log1p(d.seller_n_ads),np.log1p(d.seller_since_months),d.phone_verified],
          np.c_[d.n_photos,np.log1p(d.desc_length),d.title_length]]
    cats=[['make','model','version','fuel','gearbox','body_type','origin'],['service_history'],[],[],['city'],['seller_type'],['color']]
    out=[]
    for c in cats:
        x=d[c].fillna('NA').astype(str).copy()
        if 'model' in c:
            x['model']=x['make']+'|'+x['model'];x['version']=x['model']+'|'+x['version'].str.lower().str.strip()
        out.append(x)
    return nums,out
def design(ref,q):
    a,ac=raw(ref);b,bc=raw(q);u=[];v=[];groups=[];aux=[]
    for j,(x,z,c,k) in enumerate(zip(a,b,ac,bc)):
        imp=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)
        x=imp.fit_transform(x);z=imp.transform(z);sc=StandardScaler().fit(x)
        x=np.clip(sc.transform(x),-4,4);z=np.clip(sc.transform(z),-4,4)
        if c.shape[1]:
            enc=OneHotEncoder(min_frequency=10,max_categories=80,handle_unknown='infrequent_if_exist',sparse_output=False)
            xc=enc.fit_transform(c);zc=enc.transform(k);m=xc.mean(0);s=np.maximum(.35,np.sqrt(m*(1-m)))
            x=np.c_[x,np.clip((xc-m)/s,-4,4)];z=np.c_[z,np.clip((zc-m)/s,-4,4)]
        u.append(x);v.append(z);groups.extend([j]*x.shape[1])
    return np.column_stack(u).astype('float32'),np.column_stack(v).astype('float32'),np.array(groups)
def distribution(y):
    cls=np.searchsorted(EDGES,y,side='left');assert cls.max()<K
    Y=np.eye(K)[cls].astype('float32');cdf=np.zeros((K,len(cal.GRID)))
    for k,e in enumerate(EDGES):
        if k<2:cdf[k]=(cal.GRID>=e)
        else:
            v=np.sort(y[cls==k]);uniform=np.clip((cal.GRID-EDGES[k-1])/(e-EDGES[k-1]),0,1)
            cdf[k]=(np.searchsorted(v,cal.GRID,side='right')+uniform)/(len(v)+1)
    return Y,cdf
def forward(P,X):
    W,b,V,c,L,d,S,U,e=P
    h=np.tanh(X@W+b);z=np.tanh(h@V+c);out=z@L+d+X@S
    return out,h,z
def gradients(P,X,Y,Xmask,A,mask,aw,aux_weight,reg=True):
    W,b,V,c,L,d,S,U,e=P
    out,h,z=forward(P,X);p=softmax(out,axis=1)
    f=np.cumsum(p,axis=1)[:,:-1];t=np.cumsum(Y,axis=1)[:,:-1]
    diff=f-t;w=diff*WIDTH
    ce=logsumexp(out,axis=1)-(out*Y).sum(1);crps=(w*diff).sum(1)
    loss=float(np.mean(ce+.20*crps))
    gp=np.c_[2*np.cumsum(w[:,::-1],axis=1)[:,::-1],np.zeros(len(p))]
    g=(p-Y+.20*p*(gp-(p*gp).sum(1,keepdims=True)))/len(p)
    dz=(g@L.T)*(1-z*z);dh=(dz@V.T)*(1-h*h)
    G=[X.T@dh,dh.sum(0),h.T@dz,dz.sum(0),z.T@g,g.sum(0),X.T@g,np.zeros_like(U),np.zeros_like(e)]
    if aux_weight>0:
        _,hm,zm=forward(P,Xmask);pred=zm@U+e
        err=pred-A;wt=mask*aw
        # normalized per masked feature; Huber robust aux target on standardized observed columns
        den=max(wt.sum(),1);la=(wt*np.where(abs(err)<=1,.5*err**2,abs(err)-.5)).sum()/den
        loss+=float(aux_weight*la)
        gr=aux_weight*wt*np.clip(err,-1,1)/den
        zz=(gr@U.T)*(1-zm*zm);hh=(zz@V.T)*(1-hm*hm)
        G[0]+=Xmask.T@hh;G[1]+=hh.sum(0);G[2]+=hm.T@zz;G[3]+=zz.sum(0);G[7]+=zm.T@gr;G[8]+=gr.sum(0)
    if reg:
        for j,lam in [(0,.002),(2,.002),(4,.004),(6,.012),(7,.002)]:
            loss+=float(lam*(P[j]**2).sum());G[j]+=2*lam*P[j]
    return loss,G
def train(A,B,G,Y,cdf,seed,aux_weight):
    rng=np.random.default_rng(seed);n,dim=A.shape;ng=int(G.max())+1
    def inp(X,m):return np.c_[X*(1-m[:,G]),m].astype('float32')
    base=(Y.sum(0)+.5)/(len(Y)+.5*K)
    rng2=np.random.default_rng(seed)
    P=[rng2.normal(0,.5/np.sqrt(dim+ng),(dim+ng,48)),np.zeros(48),rng2.normal(0,.6/np.sqrt(48),(48,24)),np.zeros(24),rng2.normal(0,.06,(24,K)),np.log(base),np.zeros((dim+ng,K)),rng2.normal(0,.1/np.sqrt(24),(24,dim)),np.zeros(dim)]
    P=[x.astype('float32') for x in P]
    aw=1/np.sqrt(np.bincount(G))[G];aw=aw.astype('float32')
    # fixed aux mask independent of model variant; finite difference check in double
    x=A[:48].astype('float64');m=np.eye(ng)[np.arange(48)%ng]
    full=inp(x,m*0).astype('float64');masked=inp(x,m).astype('float64')
    q=[v.astype('float64') for v in P];_,grad=gradients(q,full,Y[:48],masked,x,m[:,G],aw,aux_weight)
    errs=[]
    for j,k in [(0,(0,0)),(4,(0,1)),(6,(1,2)),(7,(0,0))]:
        orig=q[j][k];eps=1e-5;q[j][k]=orig+eps;l1,_=gradients(q,full,Y[:48],masked,x,m[:,G],aw,aux_weight);q[j][k]=orig-eps;l2,_=gradients(q,full,Y[:48],masked,x,m[:,G],aw,aux_weight);q[j][k]=orig;errs.append(abs((l1-l2)/(2*eps)-grad[j][k]))
    assert max(errs)<1e-6,errs
    mm=[np.zeros_like(v) for v in P];vv=[np.zeros_like(v) for v in P];step=0;snap=[];history=[]
    query=inp(B,np.zeros((len(B),ng)))
    for epoch in range(80):
        for ids in np.array_split(rng.permutation(n),int(np.ceil(n/192))):
            x=A[ids];nb=len(x)
            # identical stochastic dropout and auxiliary mask generation for both arms.
            dropout=(rng.random(x.shape)>=.055).astype('float32')
            full=inp(x*dropout,np.zeros((nb,ng)))
            m=np.eye(ng,dtype='float32')[rng.integers(0,ng,nb)]
            mask=inp(x,m)
            loss,grad=gradients(P,full,Y[ids],mask,x,m[:,G],aw,aux_weight)
            step+=1;lr=.003*(.18+.82*(1-epoch/80))
            for j in range(len(P)):
                g=grad[j].astype('float32')
                mm[j]=.9*mm[j]+.1*g;vv[j]=.999*vv[j]+.001*g*g
                P[j]-=lr*(mm[j]/(1-.9**step))/(np.sqrt(vv[j]/(1-.999**step))+1e-8)
        if epoch+1 in (50,60,70,80):
            out,*_=forward(P,query);snap.append(softmax(out,axis=1))
        if epoch in (0,19,39,59,79):
            xx=inp(A,np.zeros((n,ng)));o,*_=forward(P,xx);p=softmax(o,axis=1);history.append(float(np.mean(logsumexp(o,axis=1)-(o*Y).sum(1)+.20*np.sum((np.cumsum(p,axis=1)[:,:-1]-np.cumsum(Y,axis=1)[:,:-1])**2*WIDTH,axis=1))))
    pm=np.mean(snap,axis=0,dtype=np.float64);pm/=pm.sum(1,keepdims=True)
    F=pm@cdf;F[:,-1]=1.
    assert np.isfinite(F).all() and (np.diff(F,axis=1)>=-1e-9).all()
    return F,dict(gradient_error=max(errs),training_objective=history,dim=dim,seed=seed)
def job(f):
    it,iv,_,_,_=cal.read_archive(f);d=core.d;tr,q=d.iloc[it],d.iloc[iv];assert not set(tr.seller_id)&set(q.seller_id)
    A,B,G=design(tr.drop(columns=['discount','id','seller_id']),q.drop(columns=['discount','id','seller_id']))
    Y,cdf=distribution(tr.discount.to_numpy())
    pred={};diag={}
    for name,aw in [('single',0.),('multi',.30)]:
        rr=[];dd=[]
        for s in SEEDS:
            F,meta=train(A,B,G,Y,cdf,s,aw);rr.append(F);dd.append(meta)
        pred[name]=np.mean(rr,axis=0);diag[name]=dd
        print(f,name,dd,flush=True)
    with np.load(R/f'p106_work/group_cdf_{f}.npz') as z:
        assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv);P106=z['pool_control'].astype(float)
    with np.load(R/f'p116_work/cdf_{f}.npz') as z:
        assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv);P116=z['F'].astype(float)
    a=pd.read_csv(R/f'p116_work/group_{f}.csv');assert np.array_equal(a.idx,iv) and np.array_equal(a.id,q.id) and np.allclose(a.y,q.discount)
    base=.5*(P106+P116);assert np.max(abs(cal.median(base)-a.nonlinear_pool))<1e-4
    for name,F in pred.items():
        a[name]=cal.median(F);a[name+'_pool']=cal.median(.75*base+.25*F)
    a.to_csv(D/f'group_{f}.csv',index=False);np.savez_compressed(D/f'cdf_{f}.npz',it=it,iv=iv,grid=cal.GRID,**{k:v.astype('float32') for k,v in pred.items()})
    (D/f'fit_{f}.json').write_text(json.dumps(diag,indent=2))
    print(f,{k:float(abs(a.y-a[k]).mean()) for k in ['nonlinear','nonlinear_pool','single','single_pool','multi','multi_pool']},flush=True)
    return a
if __name__=='__main__':
    fs=[int(x) for x in sys.argv[1:]] or [1,3]
    with ProcessPoolExecutor(max_workers=min(2,len(fs))) as ex:list(ex.map(job,fs))
