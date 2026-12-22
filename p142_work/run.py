"""Use observed labels only in reference to estimate response-indexed missingness odds."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,importlib.util,json,time
R=Path(__file__).resolve().parents[1];D=R/'p142_work';O=R/'deliverables/P142'
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
p=load('p141_core',R/'p141_work/run.py');core=p.core;cal=p.cal;nn=p.nn;CUT=p.CUT
import numpy as np,pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from concurrent.futures import ProcessPoolExecutor
def ybasis(y):
    y=np.asarray(y)
    return np.c_[y==0,y==.3,np.log1p(y)/3,np.sqrt(y)/5,np.maximum(y-4,0)/15,np.maximum(y-12,0)/20,np.maximum(y-24,0)/20]
def smooth_design(A,y):
    Y=ybasis(y)
    # regularized conditional label basis; interactions with age, log price,
    # seller type, photos, seller experience / condition proxies
    idx=[1,2,3,4,7,9,10,12,13]
    return np.c_[A[:,1:],Y,.7*np.einsum('ni,nj->nij',A[:,idx],Y).reshape(len(A),-1)]
def hist_design(A,y):
    return np.c_[A,np.log1p(y),y,np.asarray(y)==0,np.asarray(y)==.3]
def tilt(tr,q,modes):
    target=tr.km.isna().to_numpy().astype(int);y=tr.discount.to_numpy()
    # All fits use reference labels, query label grid below is FIXED and hypothetical.
    # Fit selection model on flex only (same population as target).
    i=tr.price_firm.eq(0).to_numpy();t=tr.iloc[np.flatnonzero(i)];y=y[i];target=target[i]
    A,B=p.context(t,q);x,z,cat=p.features(t,q);x=p.masked_features(x);z=p.masked_features(z)
    lr=LogisticRegression(C=.10,max_iter=300,solver='lbfgs').fit(smooth_design(A,y),target)
    h=HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=11,min_samples_leaf=30,learning_rate=.055,l2_regularization=10,categorical_features=cat,early_stopping=False,random_state=142).fit(hist_design(x,y),target)
    # Three integration nodes per non-atomic interval; exact values for the first two.
    lo=np.r_[0.,0.,CUT[1:-1]];hi=CUT
    assert len(lo)==len(hi)
    nodes=lo[:,None]+(hi-lo)[:,None]*np.array([.2,.5,.8])[None,:];nodes[0]=0.;nodes[1]=.3
    yp=np.tile(nodes.ravel(),len(q))
    def odds(m,T,fn):
        v=m.predict_proba(fn(np.repeat(T,nodes.size,axis=0),yp))[:,1]
        o=np.exp(.75*np.clip(logit(np.clip(v,.001,.999)),-4,4)).reshape(len(q),len(CUT),3).mean(2)
        return o
    s=odds(lr,B,smooth_design);h=odds(h,z,hist_design)
    return {'smooth':s,'hgb':h}
def apply(F,odds):
    mass=np.maximum(0,np.diff(np.c_[np.zeros(len(F)),F],axis=1))
    a=mass*odds;a/=a.sum(1,keepdims=True)
    z=np.cumsum(a,axis=1).clip(0,1);z[:,-1]=1.;nn.valid(z);return z
def job(file):
    t0=time.time();tag=file.stem;split,seed,fold=tag.split('_');seed=int(seed);fold=int(fold)
    with np.load(file) as a:z={k:a[k] for k in a.files}
    it,iv=z['it'],z['iv'];d=core.d;tr,q=d.iloc[it],d.iloc[iv]
    if split=='group':assert not set(tr.seller_id)&set(q.seller_id)
    a0=np.flatnonzero(p.mask(tr));b0=np.flatnonzero(p.mask(q));tt,qq=tr.iloc[a0],q.iloc[b0]
    assert np.array_equal(it[a0],z['ref_missing_idx']) and np.array_equal(iv[b0],z['query_missing_idx'])
    registry=json.loads((R/f'p141_work/{tag}_registry.json').read_text())
    mapping={x:k for k,x in enumerate(it[a0])};F={k:np.full((len(a0),len(CUT)),np.nan) for k in ['smooth_masked','smooth_marginal','hgb_masked']}
    for r in registry:
        a=np.array(r['train_idx']);b=np.array(r['valid_missing_idx']);t,v=d.iloc[a],d.iloc[b]
        assert not set(t.seller_id)&set(v.seller_id)
        ind=np.array([mapping[x] for x in b])
        raw=tilt(t,v,None)
        for name,base,est in [('smooth_masked','masked','smooth'),('smooth_marginal','marginal','smooth'),('hgb_masked','masked','hgb')]:
            F[name][ind]=apply(z['ref_'+base][ind],raw[est])
    for a in F.values():nn.valid(a)
    r=tilt(tr,qq,None);G={name:apply(z['query_'+base],r[est]) for name,base,est in [('smooth_masked','masked','smooth'),('smooth_marginal','marginal','smooth'),('hgb_masked','masked','hgb')]}
    A,B=p.context(tt,qq);y=tt.discount.to_numpy();metrics={};cdf={};base=z['raw_anchor_ref'];baseq=z['raw_anchor_query']
    for key in F:
        cdf['fusion_'+key],metrics['fusion_'+key]=p.calibrate(A,B,base,baseq,y,F[key],G[key])
        cdf['standalone_'+key],metrics['standalone_'+key]=p.calibrate(A,B,F[key],G[key],y)
    o=pd.read_csv(R/f'p141_work/{tag}.csv');assert np.array_equal(o.idx,iv) and np.array_equal(o.id,q.id) and np.allclose(o.y,q.discount)
    if split=='group':
        with np.load(R/f'p106_work/group_cdf_{fold}.npz') as a:
            assert np.array_equal(a['it'],it) and np.array_equal(a['iv'],iv);C=a['pool_control'][b0].astype(float)
        with np.load(R/f'p133_work/cdf_{fold}.npz') as a:
            assert np.array_equal(a['iv'],iv);old=.5*(a['regime_cdf'][b0].astype(float)+C)
    for key,Fq in cdf.items():
        V=nn.interp(Fq,CUT,cal.GRID);pp=cal.median(V);o['ratio_'+key]=np.nan;o.loc[b0,'ratio_'+key]=pp
        o['ratio_'+key+'_route']=o.champion;o.loc[b0,'ratio_'+key+'_route']=cal.median(.5*(old+V)) if split=='group' else .5*(o.champion.to_numpy()[b0]+pp)
    for key,Fq in G.items():o['ratio_raw_'+key]=np.nan;o.loc[b0,'ratio_raw_'+key]=cal.median(nn.interp(Fq,CUT,cal.GRID))
    o.to_csv(D/f'{tag}.csv',index=False);np.savez_compressed(D/f'{tag}.npz',it=it,iv=iv,cuts=CUT,ref_missing_idx=it[a0],query_missing_idx=iv[b0],**{'ref_'+k:v.astype('float32') for k,v in F.items()},**{'query_'+k:v.astype('float32') for k,v in G.items()},**{k:v.astype('float32') for k,v in cdf.items()})
    (D/f'{tag}_fit.json').write_text(json.dumps(metrics,indent=2))
    a=o[o.missing_flex];print(tag,round(time.time()-t0,1),len(a),{k:float(abs(a.y-a[k]).mean()) for k in ['champion','fusion_masked','fusion_marginal','ratio_fusion_smooth_masked','ratio_fusion_smooth_marginal','ratio_fusion_hgb_masked','ratio_fusion_smooth_masked_route','ratio_fusion_smooth_marginal_route']},flush=True)
if __name__=='__main__':
    fs=sorted((R/'p141_work').glob('group_*.npz'))+sorted((R/'p141_work').glob('hist_*.npz'))
    fs=[f for f in fs if not (D/(f.stem+'.csv')).exists()]
    if fs:
        with ProcessPoolExecutor(max_workers=min(3,len(fs))) as ex:list(ex.map(job,fs))
