"""Structured tensor-product distributional logistic GAM, small-data regime."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,importlib.util,json,time
R=Path(__file__).resolve().parents[1];D=R/'p150_work'
def load(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
p=load('p116',R/'p116_work/run.py')
project=load('p147',R/'p147_work/run.py').project
import response_cal as cal
import numpy as np,pandas as pd
from scipy.special import expit,logit
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from concurrent.futures import ProcessPoolExecutor
CUT=p.CUT[:-1]
def design(t,q,zi,zq,anchored,interact):
    def raw(d,z):
        age=2019-d.reg_year.to_numpy(float);km=d.km.to_numpy(float);pr=d.price_mad.to_numpy(float);p=np.log(np.maximum(1,np.where(pr<1000,pr*1000,pr)))
        x=np.c_[age,p,np.log1p(km),np.log1p(km/np.maximum(age,1)),d.n_photos,np.log1p(d.desc_length),np.log1p(d.seller_n_ads),d.seller_since_months,np.where(d.engine_l>10,d.engine_l/1000,d.engine_l),d.fiscal_power,d.title_length]
        binary=np.c_[d.price_firm,d.seller_type.eq('dealer'),d.km.isna(),d.phone_verified,d.first_owner,d.service_history.eq('oui'),d.service_history.isna(),d.version.isna(),pr<1000]
        if anchored:
            L=z['p0']+(1-z['p0'])*z['pm']
            x=np.c_[x,z['p0'],L,np.log1p(z['amount']),np.log1p(z['q'][:,4]),np.log1p(z['q'][:,-3]-z['q'][:,2])]
        return x,binary.astype(float)
    a,b=raw(t,zi);c,d=raw(q,zq)
    im=SimpleImputer(strategy='median',keep_empty_features=True);a=im.fit_transform(a);c=im.transform(c);s=StandardScaler().fit(a);a=np.clip(s.transform(a),-4,4);c=np.clip(s.transform(c),-4,4)
    geo=[];geoq=[]
    for city,h in t.groupby('city'):
        mu=h[['lat','lon']].to_numpy().mean(0);sd=np.maximum(h[['lat','lon']].to_numpy().std(0),.001)
        def g(z):
            k=z.city.eq(city).to_numpy(float);x=np.clip((z[['lat','lon']].to_numpy()-mu)/sd,-3,3)
            return np.c_[k,k[:,None]*x,k*(x*x).sum(1)/3]
        geo.append(g(t));geoq.append(g(q))
    def build(x,b,geo):
        # no arbitrary learned category IDs or seller identity
        z=np.c_[x,.6*np.maximum(x-.5,0),.6*np.maximum(-x-.5,0),.6*np.maximum(x+.5,0),b-.5,*geo]
        w=np.c_[np.ones(len(x)),z];pen=np.r_[.0015,np.full(z.shape[1],.022)]
        if interact:
            # fixed interactions most relevant to negotiation; regularize more heavily
            u=np.c_[x[:,:8],.5*np.maximum(x[:,:8],0)]
            rg=b[:,:3]-.5
            inter=np.einsum('ni,nj->nij',u,rg).reshape(len(x),-1)
            # age-price, age-km, price-km, seller ads-price
            pair=np.c_[x[:,0]*x[:,1],x[:,0]*x[:,2],x[:,1]*x[:,2],x[:,6]*x[:,1]]
            ex=np.c_[inter,.5*pair]
            w=np.c_[w,ex];pen=np.r_[pen,np.full(ex.shape[1],.07)]
        return w,pen
    A,pen=build(a,b,geo);B,pen2=build(c,d,geoq);assert np.array_equal(pen,pen2)
    return A,B,pen
def basis(t):
    z=np.log1p(t)/np.log(46.)
    # low-dimensional linear-spline basis with separate zero & .3 atom adjustments.
    return np.column_stack([np.ones(len(t)),z,*[np.maximum(z-k,0) for k in [.2,.4,.6,.8]],t==0,t==.3]).astype(float)
def fit(A,B,pen,F,G,y,kind):
    S=basis(CUT)
    # offsets are reference-only (empirical reference CDF for independent arm)
    L=logit(np.clip(F,.0001,.9999));Q=logit(np.clip(G,.0001,.9999))
    Y=(y[:,None]<=CUT[None,:]+1e-10).astype(float)
    W=np.diff(p.CUT)[None,:]*(.30+np.exp(-((F-.5)/.28)**2));W=W/W.sum()
    # Scale response basis by RMS, ridge on shape complexity and covariate class.
    S=S/np.maximum(np.sqrt(np.mean(S*S,axis=0)),.1)[None,:]
    P=pen[:,None]*np.array([1.,1.4,2.,2.,2.,2.,1.5,1.5])[None,:]
    def fun(v):
        M=v.reshape(A.shape[1],S.shape[1]);Z=L+A@M@S.T
        e=W*(expit(Z)-Y)
        return float(np.sum(W*(np.logaddexp(0,Z)-Y*Z))+np.sum(P*M*M)),(A.T@e@S+2*P*M).ravel()
    z=np.zeros(A.shape[1]*S.shape[1])
    res=minimize(fun,z,jac=True,method='L-BFGS-B',options={'maxiter':250,'ftol':1e-10,'gtol':2e-6})
    H=expit(Q+B@res.x.reshape(A.shape[1],S.shape[1])@S.T)
    H=project(np.c_[H,np.ones(len(H))],p.CUT)
    return np.vstack([np.interp(cal.GRID,p.CUT,row) for row in H]),dict(success=bool(res.success),iterations=int(res.nit),objective=float(res.fun),initial_objective=float(fun(z)[0]))
def job(f):
    t0=time.time();it,iv,zi,zq,ext=cal.read_archive(f);d=pd.read_csv(R/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages');t,q=d.iloc[it],d.iloc[iv]
    assert not set(t.seller_id)&set(q.seller_id)
    y=t.discount.to_numpy();A,B=cal.contextual(t,q,zi,zq)
    a,b,_=cal.calibrate(A,np.r_[A,B],ext['pit_left'],ext['pit_right'])
    err=float(max(np.max(abs(a[len(it):]-ext['a_context'])),np.max(abs(b[len(it):]-ext['b_context']))));assert err<.025
    Fr=cal.grid_fast(*cal.knots(zi,ext['levels']),CUT);Fq=cal.grid_fast(*cal.knots(zq,ext['levels']),CUT)
    F=expit(a[:len(it),None]+b[:len(it),None]*logit(np.clip(Fr,cal.EPS,1-cal.EPS)))
    G=expit(ext['a_context'][:,None]+ext['b_context'][:,None]*logit(np.clip(Fq,cal.EPS,1-cal.EPS)))
    def read(path,key):
        with np.load(R/path) as z:
            assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv)
            return z[key].astype(float)
    P116=read(f'p116_work/cdf_{f}.npz','F');P133=read(f'p133_work/cdf_{f}.npz','regime_cdf');C=read(f'p106_work/group_cdf_{f}.npz','pool_control')
    out=pd.read_csv(R/f'p133_work/group_{f}.csv');assert np.array_equal(out.idx,iv) and np.array_equal(out.id,q.id) and np.allclose(out.y,q.discount)
    cdfs={};diag={'context_replay':err}
    for k,anchored,interact in [('gam_raw',False,True),('gam_add',True,False),('gam_interact',True,True)]:
        A,B,pen=design(t,q,zi,zq,anchored,interact)
        if anchored:U,V=F,G
        else:
            offset=np.clip((y[:,None]<=CUT[None,:]+1e-10).mean(0),.001,.999)
            U=np.broadcast_to(offset,(len(t),len(CUT)));V=np.broadcast_to(offset,(len(q),len(CUT)))
        H,meta=fit(A,B,pen,U,V,y,k);diag[k]=meta
        branches={k+'_alone':H,k+'_pool':.5*(H+C)}
        if anchored:
            T=project(np.clip(P133+H-P116,0,1),cal.GRID)
            branches.update({k+'_transfer':.5*(T+C),k+'_half':.25*(T+P133)+.5*C})
        else:branches[k+'_mix']=.125*H+.375*P133+.5*C
        for n,Z in branches.items():cdfs[n]=Z;out[n]=cal.median(Z)
    out.to_csv(D/f'group_{f}.csv',index=False)
    np.savez_compressed(D/f'cdf_{f}.npz',it=it,iv=iv,grid=cal.GRID,**{k:v.astype('float32') for k,v in cdfs.items()})
    diag['seconds']=time.time()-t0;(D/f'fit_{f}.json').write_text(json.dumps(diag,indent=2))
    print(f,diag,{k:float(abs(out.y-out[k]).mean()) for k in ['nonlinear_pool','adaptive_regime_pool',*cdfs]},flush=True)
if __name__=='__main__':
    fs=[int(x) for x in sys.argv[1:]] or [1,3]
    with ProcessPoolExecutor(max_workers=min(2,len(fs))) as ex:list(ex.map(job,fs))
