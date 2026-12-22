"""Target-free counterfactual price comparison by market regime."""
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
from scipy.special import logit
from scipy.spatial.distance import cdist
from sklearn.ensemble import HistGradientBoostingClassifier
from concurrent.futures import ProcessPoolExecutor
D=R/'p123_work';O=R/'deliverables/P123'
def pack(d):
    assert 'discount' not in d and 'id' not in d and 'n_messages' not in d
    p=d.price_mad.to_numpy(float);p=np.log(np.maximum(1,np.where(p<1000,p*1000,p)))
    age=2019-d.reg_year.to_numpy(float);km=np.log1p(d.km.to_numpy(float))
    eng=np.where(d.engine_l>10,d.engine_l/1000,d.engine_l)
    opts=d.filter(regex='^opt_').sum(1).to_numpy()
    a=np.c_[age,km,eng,opts,p,d.fiscal_power,d.first_owner,d.service_history.eq('oui')]
    c=d[['make','model','fuel','gearbox','body_type','origin','city','version']].fillna('NA').astype(str).to_numpy()
    return a,c,d[['lat','lon']].to_numpy(float),d.seller_id.to_numpy()
def quant(v,w,q):
    ix=np.argsort(v,axis=1);a=np.take_along_axis(v,ix,axis=1);b=np.take_along_axis(w,ix,axis=1)
    return a[np.arange(len(v)),np.argmax(np.cumsum(b,axis=1)>=q,axis=1)]
def market(ref,q):
    A,C,G,S=pack(ref);B,E,H,T=pack(q)
    firm=ref.price_firm.eq(1).to_numpy();dealer=ref.seller_type.eq('dealer').to_numpy()
    # Overall, then four counterfactual seller/regime price distributions.
    groups=[np.ones(len(ref),bool),firm&dealer,firm&~dealer,~firm&dealer,~firm&~dealer]
    allout=[]
    for lo in range(0,len(q),128):
        sl=slice(lo,min(lo+128,len(q)));u=B[sl];v=E[sl];z=H[sl]
        dy=(A[None,:,0]-u[:,None,0])/4.5;dk=(A[None,:,1]-u[:,None,1])/.95;de=(A[None,:,2]-u[:,None,2])/.7
        eq=[v[:,i,None]==C[None,:,i] for i in range(C.shape[1])]
        # No distance in asking price: compare only ex ante vehicle specs.
        dist=dy**2+np.minimum(np.nan_to_num(de**2,nan=1),4)+np.where(np.isfinite(dk),np.minimum(dk**2,5),.6*(np.isfinite(A[None,:,1])!=np.isfinite(u[:,None,1])))+3.3*(~eq[0])+2.6*(~eq[1])+.7*(~eq[2])+.8*(~eq[3])+1.*(~eq[4])+.35*(~eq[5])+.5*(~eq[6])+.25*(~eq[7])+.18*np.minimum(abs(A[None,:,3]-u[:,None,3]),8)
        dist+=np.where(eq[6],np.minimum(cdist(z,G,'sqeuclidean')/.0015,2),0)
        dist=np.where(T[sl,None]==S[None,:],np.inf,dist)
        features=[];pred=[]
        for group in groups:
            d=np.where(group[None,:],dist,np.inf);K=min(100,int(group.sum()))
            ix=np.argpartition(d,K-1,axis=1)[:,:K];dd=np.take_along_axis(d,ix,axis=1)
            minn=dd.min(1);assert np.isfinite(minn).all()
            w=np.exp(-np.maximum(dd-minn[:,None],0)/1.1);w/=w.sum(1,keepdims=True)
            assert not np.any((T[sl,None]==S[ix])&(w>0))
            p=A[ix,4]
            # Smooth local hedonic adjustment; remaining peer dispersion
            # gives rank conditional on observed technology and odometer.
            X=np.stack([np.ones_like(p),dy[np.arange(len(u))[:,None],ix],np.nan_to_num(dk[np.arange(len(u))[:,None],ix]),np.nan_to_num(de[np.arange(len(u))[:,None],ix])],axis=2)
            gram=np.einsum('nki,nk,nkj->nij',X,w,X)+np.diag([1e-7,.15,.18,.2])[None,:,:]
            rhs=np.einsum('nki,nk,nk->ni',X,w,p);beta=np.linalg.solve(gram,rhs[:,:,None])[:,:,0]
            padj=p-(X[:,:,1:]*beta[:,None,1:]).sum(2)
            med=quant(padj,w,.5);wid=np.maximum(.08,quant(padj,w,.85)-quant(padj,w,.15))
            rank=(w*(padj<u[:,4,None])).sum(1)+.5*(w*(padj==u[:,4,None])).sum(1)
            neff=1/np.maximum((w*w).sum(1),1e-9)
            pred.append(med)
            features.append(np.c_[u[:,4]-med,(u[:,4]-med)/wid,wid,rank,np.log1p(neff),minn])
        # Difference between flexible and firm benchmark price at same
        # technology and seller type; differences in seller type at same regime.
        features.append(np.c_[pred[3]-pred[1],pred[4]-pred[2],pred[1]-pred[2],pred[3]-pred[4]])
        allout.append(np.column_stack(features))
    r=np.concatenate(allout)
    assert np.isfinite(r).all()
    return r
def job(f):
    it,iv,zi,zq,ext=cal.read_archive(f);d=core.d;tr,q=d.iloc[it],d.iloc[iv];assert not set(tr.seller_id)&set(q.seller_id)
    rt=tr.drop(columns=['discount','id']);rq=q.drop(columns=['discount','id'])
    u,v=market(rt,rt),market(rt,rq)
    np.savez_compressed(D/f'features_{f}.npz',it=it,iv=iv,A=u,B=v)
    A,B=cal.contextual(tr,q,zi,zq);A=np.c_[A,u];B=np.c_[B,v]
    k,l=cal.knots(zi,ext['levels']);Ft=cal.grid_fast(k,l,cal.CUT);y=tr.discount.to_numpy()
    Y=(y[:,None]<=cal.CUT[None,:]+1e-10).astype(np.int8)
    w=np.r_[np.diff(cal.CUT),2.][None,:]*(.30+np.exp(-((Ft-.5)/.28)**2));w=(w/w.mean()).ravel()
    X=cal.expand(A,Ft,cal.CUT)
    m=HistGradientBoostingClassifier(max_iter=180,max_leaf_nodes=15,max_depth=4,min_samples_leaf=200,learning_rate=.055,l2_regularization=15,monotonic_cst=[0]*(X.shape[1]-2)+[1,1],early_stopping=False,random_state=116)
    m.fit(X,Y.ravel(),sample_weight=w)
    F=np.concatenate([m.predict_proba(cal.expand(a,b,cal.GRID))[:,1].reshape(len(a),len(cal.GRID)) for a,b in zip(np.array_split(B,16),np.array_split(ext['F_raw'],16))])
    assert np.isfinite(F).all() and (np.diff(F,axis=1)>=-1e-8).all();F[:,-1]=1.
    with np.load(R/f'p106_work/group_cdf_{f}.npz') as z:
        assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv);F106=z['pool_control'].astype(float)
    a=pd.read_csv(R/f'p116_work/group_{f}.csv');assert np.array_equal(a.idx,iv) and np.array_equal(a.id,q.id) and np.allclose(a.y,q.discount)
    a['P123']=cal.median(F);a['P123_pool']=cal.median(.5*(F+F106));mask=(q.price_firm.eq(0)&q.km.notna()).to_numpy()
    a['P123_route']=np.where(mask,a.P123_pool,a.nonlinear_pool);a['priority']=mask
    a.to_csv(D/f'group_{f}.csv',index=False);np.savez_compressed(D/f'cdf_{f}.npz',it=it,iv=iv,grid=cal.GRID,F=F.astype('float32'))
    print(f,{k:float(abs(a.y-a[k]).mean()) for k in ['nonlinear','nonlinear_pool','P123','P123_pool','P123_route']},flush=True)
    return a
if __name__=='__main__':
    fs=[int(x) for x in sys.argv[1:]] or [1,3]
    with ProcessPoolExecutor(max_workers=min(2,len(fs))) as ex:list(ex.map(job,fs))
