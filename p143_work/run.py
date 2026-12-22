"""Matched anchor-residual LAD on natural missing segment, P104 historical pilots."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,importlib.util,json
R=Path(__file__).resolve().parents[1];D=R/'p143_work';O=R/'deliverables/P143'
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
p=load('p141_core',R/'p141_work/run.py');core=p.core;cal=p.cal;nn=p.nn;CUT=p.CUT
import numpy as np,pandas as pd
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from concurrent.futures import ProcessPoolExecutor
def shape(F,anchor):
    # Only evaluation at predicted anchor, not actual response.
    pp=np.vstack([np.interp([max(0,v-(1+v)*.35),v,v+(1+v)*.35],CUT,row) for v,row in zip(anchor,F)])
    inv=np.vstack([np.interp([.10,.25,.50,.75,.90],row,CUT) for row in F])
    return np.c_[F[:,:2],pp,(inv[:,2]-anchor)/(1+anchor),(inv[:,3]-inv[:,1])/(1+anchor),(inv[:,4]-inv[:,0])/(1+anchor)]
def normalize(A,B):
    im=SimpleImputer(strategy='median',keep_empty_features=True);a=im.fit_transform(A);b=im.transform(B);sc=StandardScaler().fit(a)
    return np.clip(sc.transform(a),-4,4),np.clip(sc.transform(b),-4,4)
def fit(A,B,pr,pq,y,tt,qq):
    a,b=normalize(A,B)
    d=tt.seller_type.eq('dealer').to_numpy(float)-.5;e=qq.seller_type.eq('dealer').to_numpy(float)-.5
    a=np.c_[np.ones(len(a)),a,d,.4*a*d[:,None]];b=np.c_[np.ones(len(b)),b,e,.4*b*e[:,None]]
    s=np.maximum(1.,1+pr);sq=np.maximum(1.,1+pq);w=s/s.sum();y=(y-pr)/s
    pen=np.full(a.shape[1],.08);pen[0]=.008;pen[1+A.shape[1]]=.04
    def fun(v):
        z=y-a@v;r=np.sqrt(z*z+.07**2)
        return float(w@r+pen@(v*v)),-a.T@(w*z/r)+2*pen*v
    m=minimize(fun,np.zeros(a.shape[1]),method='L-BFGS-B',jac=True,options=dict(maxiter=250,ftol=1e-10))
    delta=np.clip(sq*(b@m.x),-4,4);return delta,dict(success=bool(m.success),n_parameters=int(len(m.x)),objective=float(m.fun),mean_delta=float(delta.mean()),mean_abs_delta=float(abs(delta).mean()))
def job(seed):
    tag=f'hist_{seed}_1'
    with np.load(R/f'p141_work/{tag}.npz') as z:a={k:z[k] for k in z.files}
    with np.load(R/f'p142_work/{tag}.npz') as z:b={k:z[k] for k in z.files}
    it,iv=a['it'],a['iv'];assert np.array_equal(it,b['it']) and np.array_equal(iv,b['iv'])
    d=core.d;tr,q=d.iloc[it],d.iloc[iv];i=np.flatnonzero(p.mask(tr));j=np.flatnonzero(p.mask(q));tt,qq=tr.iloc[i],q.iloc[j]
    assert np.array_equal(it[i],a['ref_missing_idx']) and np.array_equal(iv[j],a['query_missing_idx'])
    with np.load(R/f'p104_work/aligned_ref_{seed}_1.npz') as z:
        assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv);pr=z['p103'][i];r100=z['p100'][i];r102=z['p102'][i]
    o=pd.read_csv(R/f'p141_work/{tag}.csv');assert np.array_equal(o.idx,iv) and np.array_equal(o.id,q.id) and np.allclose(o.y,q.discount)
    pq=o.champion.to_numpy()[j];q100=o.P100.to_numpy()[j];q102=o.P102_plus.to_numpy()[j]
    U,V=p.context(tt,qq);U=U[:,1:];V=V[:,1:]
    def ex(z,x,g):
        scale=1+z
        return np.c_[np.log1p(z),(x-z)/scale,(g-z)/scale,abs(x-g)/scale]
    X=np.c_[U,ex(pr,r100,r102)];Z=np.c_[V,ex(pq,q100,q102)]
    C=shape(a['raw_anchor_ref'],pr);D0=shape(a['raw_anchor_query'],pq)
    # Matched compact contrasts, not a wide redundant stack of predictions.
    def extras(z,base,anchor):
        C=shape(z,anchor);return C-shape(base,anchor)
    raw=np.c_[extras(a['ref_masked'],a['raw_anchor_ref'],pr),extras(a['ref_marginal'],a['ref_point'],pr),extras(a['ref_native'],a['ref_masked'],pr),extras(b['ref_smooth_masked'],a['ref_masked'],pr)]
    rawq=np.c_[extras(a['query_masked'],a['raw_anchor_query'],pq),extras(a['query_marginal'],a['query_point'],pq),extras(a['query_native'],a['query_masked'],pq),extras(b['query_smooth_masked'],a['query_masked'],pq)]
    diag={};deltas={}
    for key,T,W in [('context',X,Z),('p110',np.c_[X,C],np.c_[Z,D0]),('latent',np.c_[X,C,raw],np.c_[Z,D0,rawq])]:
        delta,diag[key]=fit(T,W,pr,pq,tt.discount.to_numpy(),tt,qq);deltas[key]=delta
        for factor in [.5,1.]:
            label=f'lad_{key}_{factor}';o[label]=o.champion;o.loc[j,label]=np.maximum(0,pq+factor*delta)
    o.to_csv(D/f'{tag}.csv',index=False);(D/f'{tag}_fit.json').write_text(json.dumps(diag,indent=2))
    np.savez_compressed(D/f'{tag}.npz',it=it,iv=iv,query_missing_idx=iv[j],**deltas)
    z=o[o.missing_flex];print(seed,len(z),{k:float(abs(z.y-z[k]).mean()) for k in ['champion','lad_context_1.0','lad_p110_1.0','lad_latent_1.0','lad_latent_0.5']},flush=True)
    return o
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as ex:list(ex.map(job,core.SEEDS))
