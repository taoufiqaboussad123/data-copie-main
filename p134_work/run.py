"""Historical integration of new spatial residual field into actual P99 ordinal."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,importlib.util
R=Path(__file__).resolve().parents[1]
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
p118=load('p118_core',R/'p118_work/run.py')
p133=load('p133_core',R/'p133_work/run.py')
core=p118.core;h=p118.h;rr=p118.rr;cal=p133.cal
import numpy as np,pandas as pd,json
from concurrent.futures import ProcessPoolExecutor
D=R/'p134_work';O=R/'deliverables/P134'
def job(s):
    f=1;d=core.d
    it,iv,C,p,V,pv,M,Mq,T4=h.cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv]
    N,Nq,_,_=h.get_transfer(s,f,it,iv);G,Gq=h.get_geo(s,f,it,iv);H,Hq=h.get_hed(s,f,it,iv)
    E,Eq=h.compact(H,M),h.compact(Hq,Mq);k=np.r_[np.arange(11),np.arange(11,N.shape[1],6),np.arange(12,N.shape[1],6),np.arange(13,N.shape[1],6)]
    X=np.c_[C,M,N[:,k],G,E];A=np.c_[V,Mq,Nq[:,k],Gq,Eq]
    with np.load(R/f'p97_work/refpred_v2_calibrated_{s}_{f}.npz') as z:
        assert np.array_equal(z['idx'],it);r={k:z[k] for k in z.files if k!='idx'}
    pa=rr.proxies(r,tr,p)['proxy'];b99=p118.archive(R/f'deliverables/P99/oof_{s}.csv',iv,q)
    pq=b99.P98.to_numpy();y=tr.discount.to_numpy();key='hedcal::resid_proxy_relative_1.0';old=b99[key].to_numpy()
    base=rr.ordinal(X,y,pa,A,pq,'relative',1.)
    err=np.max(abs(base-old));assert err<1e-8,err
    zi,zq,levels=core.read_p110(s,it,iv);U,Uq=cal.contextual(tr,q,zi,zq)
    with np.load(R/f'p132_work/cdf_{s}.npz') as z:
        assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv);Meta=z['meta'].astype(float)
    Y=(y[:,None]<=cal.CUT[None,:]+1e-10).astype(float);res=Y-Meta
    Z=p133.features(tr,tr,U,U,res);Zq=p133.features(tr,q,U,Uq,res)
    W=np.r_[np.diff(cal.CUT),2.][None,:]*(.30+np.exp(-((Meta-.5)/.22)**2))
    g=p133.solve(Z,res,W,p133.PRIOR,.0007);c=np.tile(g,(4,1));rg=p133.regime(tr);rq=p133.regime(q)
    for j in range(4):
        i=rg==j
        if i.sum()>=100:c[j]=p133.solve(Z[i],res[i],W[i],g,.002)
    a=np.einsum('nkj,nj->nk',Z,c[rg]);b=np.einsum('nkj,nj->nk',Zq,c[rq])
    ix=np.array([int(np.argmin(abs(cal.CUT-t))) for t in [0.,.3,2.,5.,8.,12.,16.,20.]])
    new=rr.ordinal(np.c_[X,a[:,ix]],y,pa,np.c_[A,b[:,ix]],pq,'relative',1.)
    z=pd.read_csv(R/f'p118_work/pilot_{s}.csv');assert np.array_equal(z.idx,iv) and np.array_equal(z.id,q.id) and np.allclose(z.y,q.discount)
    assert np.max(abs(z.expert-base))<1e-8
    mask=p118.masks(q)['except_private_flex_missing'];z['P134_expert']=new
    z['P99_P134']=np.maximum(0,z.P99+.35*mask*(new-base))
    z['P104T_P134_frozen']=np.maximum(0,z.P104T+(z.P99_P134-z.P99)*z.transfer)
    z.to_csv(D/f'pilot_{s}.csv',index=False);(D/f'fit_{s}.json').write_text(json.dumps({'parity':float(err),'global':g.tolist(),'regime':c.tolist()},indent=2))
    print(s,{k:float(abs(z.y-z[k]).mean()) for k in ['expert','P134_expert','P99','P99_P134','P104T','P104T_P134_frozen']},flush=True)
    return z
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as ex:o=pd.concat(list(ex.map(job,core.SEEDS)),ignore_index=True)
    o.to_csv(O/'P134_OOF.csv',index=False);rows=[]
    for scope,z in [('pooled',o),*list(o.groupby('seed'))]:
        for k,c in [('P134_expert','expert'),('P99_P134','P99'),('P104T_P134_frozen','P104T')]:
            g=abs(z.y-z[c])-abs(z.y-z[k]);lo,hi=core.ci(z,g)
            rows.append(dict(scope=scope,model=k,control=c,n=len(z),n_unique=z.idx.nunique(),mae=abs(z.y-z[k]).mean(),control_mae=abs(z.y-z[c]).mean(),gain=g.mean(),ci_lo=lo,ci_hi=hi))
    a=pd.DataFrame(rows);a.to_csv(O/'P134_RESULTS.csv',index=False);print(a.to_string(index=False),flush=True)
