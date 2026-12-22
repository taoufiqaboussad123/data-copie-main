"""Geographic residual field using meta-stage crossfit P116 inside outer reference."""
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
from scipy.spatial.distance import cdist
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from concurrent.futures import ProcessPoolExecutor
D=R/'p131_work';O=R/'deliverables/P131'
def crossfit(A,F,Y,tr):
    r=np.zeros_like(F);seen=np.zeros(len(A),bool)
    groups=tr.seller_id.to_numpy()
    for n,(a,b) in enumerate(GroupKFold(3,shuffle=True,random_state=131).split(A,groups=groups),1):
        assert not set(groups[a])&set(groups[b]) and not seen[b].any()
        x=cal.expand(A[a],F[a],cal.CUT)
        w=np.r_[np.diff(cal.CUT),2.][None,:]*(.30+np.exp(-((F[a]-.5)/.28)**2));w=(w/w.mean()).ravel()
        m=HistGradientBoostingClassifier(max_iter=180,max_leaf_nodes=15,max_depth=4,min_samples_leaf=200,learning_rate=.055,l2_regularization=15,monotonic_cst=[0]*(x.shape[1]-2)+[1,1],early_stopping=False,random_state=116)
        m.fit(x,Y[a].ravel(),sample_weight=w)
        r[b]=m.predict_proba(cal.expand(A[b],F[b],cal.CUT))[:,1].reshape(len(b),len(cal.CUT))
        seen[b]=True
    assert seen.all() and np.isfinite(r).all() and (np.diff(r,axis=1)>=-1e-8).all()
    return r
def field(tr,q,A,B,res):
    s=tr.seller_id.to_numpy();t=q.seller_id.to_numpy()
    a=tr[['lat','lon']].to_numpy(float);b=q[['lat','lon']].to_numpy(float)
    # Fixed context weight, no target-specific metric learning.
    ix=[1,2,4,5,6,7,19,20,21,22,23,24,25] # P110 context columns incl. intercept
    x=A[:,ix];z=B[:,ix]
    rr=[];cc=[];eff=[]
    for lo in range(0,len(q),128):
        sl=slice(lo,min(lo+128,len(q)));geo=cdist(b[sl],a,'sqeuclidean');g=cdist(z[sl],x,'sqeuclidean')/len(ix)
        eq=tr.city.to_numpy()[None,:]==q.city.to_numpy()[sl,None]
        valid=eq&(t[sl,None]!=s[None,:])
        regime=(tr.price_firm.to_numpy()[None,:]==q.price_firm.to_numpy()[sl,None])*(tr.seller_type.to_numpy()[None,:]==q.seller_type.to_numpy()[sl,None])
        w=valid*np.exp(-g/1.5)*(.25+.75*regime)
        wm=w.sum(1);prior=(w@res)/np.maximum(wm[:,None]+6,1e-12)
        loc=[];contrast=[];ee=[]
        for h in [.008,.025]:
            p=w*np.exp(-.5*geo/h**2);n=p.sum(1)
            est=(p@res)/(n[:,None]+6)
            loc.append(est);contrast.append(est-prior*n[:,None]/(n[:,None]+6));ee.append(n)
        rr.append(.5*(loc[0]+loc[1]));cc.append(.5*(contrast[0]+contrast[1]));eff.append(np.column_stack(ee))
    return np.concatenate(rr),np.concatenate(cc),np.concatenate(eff)
def correct(base,delta):
    F=base+np.vstack([np.interp(cal.GRID,cal.CUT,z) for z in delta])
    w=np.r_[np.diff(cal.GRID),.1]
    iso=IsotonicRegression(increasing=True,y_min=0,y_max=1)
    F=np.vstack([iso.fit_transform(cal.GRID,np.clip(x,0,1),sample_weight=w) for x in F])
    F[:,-1]=1.;assert np.isfinite(F).all() and (np.diff(F,axis=1)>=-1e-9).all()
    return F
def job(f):
    it,iv,zi,zq,ext=cal.read_archive(f);d=core.d;tr,q=d.iloc[it],d.iloc[iv];assert not set(tr.seller_id)&set(q.seller_id)
    A,B=cal.contextual(tr,q,zi,zq);v,u=cal.knots(zi,ext['levels']);F=cal.grid_fast(v,u,cal.CUT)
    Y=(tr.discount.to_numpy()[:,None]<=cal.CUT[None,:]+1e-10).astype(float)
    meta=crossfit(A,F,Y,tr);res=Y-meta
    loc,con,eff=field(tr,q,A,B,res)
    with np.load(R/f'p116_work/cdf_{f}.npz') as z:
        assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv);base=z['F'].astype(float)
    with np.load(R/f'p106_work/group_cdf_{f}.npz') as z:
        assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv);C=z['pool_control'].astype(float)
    x=correct(base,loc);z=correct(base,con)
    a=pd.read_csv(R/f'p116_work/group_{f}.csv');assert np.array_equal(a.idx,iv) and np.array_equal(a.id,q.id) and np.allclose(a.y,q.discount)
    assert np.max(abs(cal.median(.5*(base+C))-a.nonlinear_pool))<1e-4
    a['local']=cal.median(x);a['contrast']=cal.median(z);a['local_pool']=cal.median(.5*(x+C));a['contrast_pool']=cal.median(.5*(z+C))
    a.to_csv(D/f'group_{f}.csv',index=False);np.savez_compressed(D/f'cdf_{f}.npz',it=it,iv=iv,grid=cal.GRID,local=x.astype('float32'),contrast=z.astype('float32'),meta=meta.astype('float32'),cuts=cal.CUT,eff=eff)
    print(f,{k:float(abs(a.y-a[k]).mean()) for k in ['nonlinear','nonlinear_pool','local','local_pool','contrast','contrast_pool']},flush=True)
    return a
if __name__=='__main__':
    fs=[int(s) for s in sys.argv[1:]] or [1,3]
    with ProcessPoolExecutor(max_workers=min(2,len(fs))) as ex:list(ex.map(job,fs))
