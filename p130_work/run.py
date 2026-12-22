"""Unsupervised geographic context conditional composition, city-specific."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,importlib.util
R=Path(__file__).resolve().parents[1]
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
core=load('p114_core',R/'p114_work/run.py')
cal=load('p116_core',R/'p116_work/run.py')
geo=load('p123_core',R/'p123_work/run.py')
import numpy as np,pandas as pd
from scipy.spatial.distance import cdist
from sklearn.ensemble import HistGradientBoostingClassifier
from concurrent.futures import ProcessPoolExecutor
D=R/'p130_work';O=R/'deliverables/P130'
def raw(d):
    p=d.price_mad.to_numpy(float);p=np.log(np.maximum(1,np.where(p<1000,p*1000,p)));km=np.log1p(d.km.to_numpy(float))
    return np.c_[p,2019-d.reg_year,km,d.km.isna(),d.price_firm,d.seller_type.eq('dealer'),np.log1p(d.seller_n_ads),np.log1p(d.seller_since_months),d.n_photos,np.log1p(d.desc_length),d.filter(regex='^opt_').sum(1),d.first_owner,d.service_history.eq('oui'),d.phone_verified]
def neighborhood(ref,q):
    assert 'discount' not in ref and 'id' not in ref and 'n_messages' not in ref and 'discount' not in q and 'id' not in q and 'n_messages' not in q
    a,b=raw(ref),raw(q);A=np.zeros((len(q),3*8));B=np.zeros((len(q),3*(a.shape[1]*2+5)))
    for city in q.city.unique():
        ix=np.flatnonzero(ref.city.eq(city));j=np.flatnonzero(q.city.eq(city));assert len(ix)>50
        s=ref.iloc[ix].seller_id.to_numpy();t=q.iloc[j].seller_id.to_numpy()
        x=ref.iloc[ix][['lat','lon']].to_numpy();z=q.iloc[j][['lat','lon']].to_numpy()
        # Physical scaling of longitude in local horizontal metric.
        scale=np.array([111.,111.*np.cos(np.deg2rad(x[:,0].mean()))])
        dist=cdist(z*scale,x*scale);dist=np.where(t[:,None]==s[None,:],np.inf,dist)
        order=np.argsort(dist,axis=1)
        xx=a[ix];zz=b[j];uu=np.nan_to_num(xx,nan=0.);isf=np.isfinite(xx)
        # City-level means use all other sellers (not query same seller).
        allowed=(t[:,None]!=s[None,:]).astype(float)
        cm=(allowed@uu)/np.maximum(allowed@isf.astype(float),1)
        av=[];bv=[]
        for n in [20,60,160]:
            kk=min(n,len(x));k=order[:,:kk];r=np.take_along_axis(dist,k,axis=1);valid=np.isfinite(r)
            rmax=np.max(np.where(valid,r,0),axis=1);rmax=np.maximum(rmax,.20)
            w=np.where(valid,np.exp(-.5*(r/rmax[:,None])**2),0.);w/=np.maximum(w.sum(1,keepdims=True),1e-10)
            assert not np.any((t[:,None]==s[k])&(w>0))
            nei=xx[k];wf=w[:,:,None]*np.isfinite(nei);wf/=np.maximum(wf.sum(1,keepdims=True),1e-10)
            mu=(wf*np.nan_to_num(nei,nan=0.)).sum(1)
            dxy=(x[k]-z[:,None,:])*scale;cen=(w[:,:,None]*dxy).sum(1)
            mat=dxy-cen[:,None,:];cv=np.einsum('nki,nk,nkj->nij',mat,w,mat);eig=np.linalg.eigvalsh(cv)
            norm=np.maximum(np.sum(eig,axis=1),1e-9)
            av.append(np.c_[np.log1p(rmax),np.log1p(r[:,0]),np.log1p((w*np.where(valid,r,0)).sum(1)),cen/rmax[:,None],eig[:,0]/norm,eig[:,1]/norm,np.log1p(1/(w*w).sum(1))])
            # Covariate deviations relative to city baseline and own observed
            # car. Add local fraction of own body/make (not identity).
            match=(ref.iloc[ix].make.to_numpy()[k]==q.iloc[j].make.to_numpy()[:,None])
            cmatch=(ref.iloc[ix].body_type.fillna('NA').to_numpy()[k]==q.iloc[j].body_type.fillna('NA').to_numpy()[:,None])
            bv.append(np.c_[mu-cm,np.nan_to_num(zz-mu),np.sqrt((wf*np.nan_to_num((nei-mu[:,None,:])**2,nan=0)).sum(1))[:,[0,1,2]],(w*match).sum(1),(w*cmatch).sum(1)])
        A[j]=np.column_stack(av);B[j]=np.column_stack(bv)
    assert np.isfinite(A).all() and np.isfinite(B).all()
    return A,B
def fit(A,B,F,Fq,Y,w):
    X=cal.expand(A,F,cal.CUT)
    m=HistGradientBoostingClassifier(max_iter=180,max_leaf_nodes=15,max_depth=4,min_samples_leaf=200,learning_rate=.055,l2_regularization=15,monotonic_cst=[0]*(X.shape[1]-2)+[1,1],early_stopping=False,random_state=116)
    m.fit(X,Y.ravel(),sample_weight=w)
    F=np.concatenate([m.predict_proba(cal.expand(a,b,cal.GRID))[:,1].reshape(len(a),len(cal.GRID)) for a,b in zip(np.array_split(B,16),np.array_split(Fq,16))])
    assert np.isfinite(F).all() and (np.diff(F,axis=1)>=-1e-8).all();F[:,-1]=1.
    return F
def job(f):
    it,iv,zi,zq,ext=cal.read_archive(f);d=core.d;tr,q=d.iloc[it],d.iloc[iv];assert not set(tr.seller_id)&set(q.seller_id)
    aa,bb=neighborhood(tr.drop(columns=['discount','id']),tr.drop(columns=['discount','id']))
    aq,bq=neighborhood(tr.drop(columns=['discount','id']),q.drop(columns=['discount','id']))
    np.savez_compressed(D/f'features_{f}.npz',it=it,iv=iv,dens=aa,densq=aq,comp=bb,compq=bq)
    A,B=cal.contextual(tr,q,zi,zq);v,u=cal.knots(zi,ext['levels']);F=cal.grid_fast(v,u,cal.CUT)
    Y=(tr.discount.to_numpy()[:,None]<=cal.CUT[None,:]+1e-10)
    w=np.r_[np.diff(cal.CUT),2.][None,:]*(.30+np.exp(-((F-.5)/.28)**2));w=(w/w.mean()).ravel()
    F0=fit(np.c_[A,aa],np.c_[B,aq],F,ext['F_raw'],Y,w)
    F1=fit(np.c_[A,aa,bb],np.c_[B,aq,bq],F,ext['F_raw'],Y,w)
    with np.load(R/f'p106_work/group_cdf_{f}.npz') as z:
        assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv);C=z['pool_control'].astype(float)
    a=pd.read_csv(R/f'p116_work/group_{f}.csv');assert np.array_equal(a.idx,iv) and np.array_equal(a.id,q.id) and np.allclose(a.y,q.discount)
    a['density']=cal.median(F0);a['composition']=cal.median(F1);a['density_pool']=cal.median(.5*(F0+C));a['composition_pool']=cal.median(.5*(F1+C))
    a.to_csv(D/f'group_{f}.csv',index=False);np.savez_compressed(D/f'cdf_{f}.npz',it=it,iv=iv,grid=cal.GRID,density=F0.astype('float32'),composition=F1.astype('float32'))
    print(f,{k:float(abs(a.y-a[k]).mean()) for k in ['nonlinear','nonlinear_pool','density','density_pool','composition','composition_pool']},flush=True)
if __name__=='__main__':
    fs=[int(s) for s in sys.argv[1:]] or [1,3]
    with ProcessPoolExecutor(max_workers=min(2,len(fs))) as ex:list(ex.map(job,fs))
