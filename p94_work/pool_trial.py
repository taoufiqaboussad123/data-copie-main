import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'deliverables/P93'))
from calibration import hgb_cdf,param_cdf,ordinal_cdf,median,GRID,aux_matrix
from trial import ordinals,mixture
from p93_run import arrays,take
from sklearn.model_selection import GroupKFold
import pandas as pd,numpy as np
from scipy.special import expit,logit
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
def build_cdfs(X,S,E,L,V,t,s,y,p,A,B,Q,R,W,tv,sv,pv,G,F,Gq,Fq):
    Z=np.column_stack([X,E,L]);C=np.column_stack([S,E,L]);Zq=np.column_stack([A,Q,R]);Cq=np.column_stack([B,Q,R])
    f0=hgb_cdf(X,y,p,A,pv);f1=hgb_cdf(Z,y,p,Zq,pv);f2=hgb_cdf(C,y,p,Cq,pv)
    f3=param_cdf(C,y,p,Cq,pv);f4=ordinal_cdf(C,y,p,Cq,pv)
    old=(f0+f1+2*f2+2*f3+f4)/7
    aux,_=aux_matrix(S,E,L,V,t,s);auxq,_=aux_matrix(B,Q,R,W,tv,sv)
    fs=ordinals(aux,y,p,s,auxq,pv,sv)
    fm=mixture(aux,y,p,auxq,pv)
    fo=np.mean([fs[k] for k in ['ord0.12','ord0.5','ord1.5']],axis=0)
    new=(fo+fs['tree7']+fs['tree15']+fm)/4
    enrich=np.column_stack([C,G]);enrichq=np.column_stack([Cq,Gq])
    ix=np.array([0,1,3,4,7,9]);j=np.r_[ix,11+ix,22+ix,33+ix]
    small=np.column_stack([C,G[:,:7],F[:,j]]);smallq=np.column_stack([Cq,Gq[:,:7],Fq[:,j]])
    ff=hgb_cdf(enrich,y,p,enrichq,pv);fg=hgb_cdf(small,y,p,smallq,pv);fp=param_cdf(small,y,p,smallq,pv,lam=.12)
    geo=(ff+fg+fp)/3
    return old,new,geo
def blends(F,N,G,aux,missing):
    ans={}
    for name,weights in [('cdf_uniform',(.5,.25,.25)),('cdf_old70',(.7,.15,.15)),('cdf_new50',(.5,.5,0)),
                         ('cdf_geo50',(.5,0,.5))]:
        mix=weights[0]*F+weights[1]*N+weights[2]*G
        lm=expit(weights[0]*logit(np.clip(F,1e-5,1-1e-5))+weights[1]*logit(np.clip(N,1e-5,1-1e-5))+weights[2]*logit(np.clip(G,1e-5,1-1e-5)))
        ans[name]=.75*median(mix)+.25*aux
        ans[name+'_logit']=.75*median(lm)+.25*aux
        ans[name+'_noaux']=median(mix)
    wn=np.where(missing,.5,.2)[:,None];wg=np.where(missing,.1,.25)[:,None]
    mix=(1-wn-wg)*F+wn*N+wg*G
    ans['cdf_segment']=.75*median(mix)+.25*aux
    ans['cdf_segment_noaux']=median(mix)
    ans['cdf_segment_logit']=.75*median(expit((1-wn-wg)*logit(np.clip(F,1e-5,1-1e-5))+wn*logit(np.clip(N,1e-5,1-1e-5))+wg*logit(np.clip(G,1e-5,1-1e-5))))+.25*aux
    return ans
def run(j):
    seed,f=j;d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    idx,p,X,S,E,L,V,t,s=arrays(ROOT/'artifacts',d,seed,f,ROOT/'p93_work')
    y=d.discount.to_numpy()[idx];g=d.seller_id.to_numpy()[idx];miss=d.km.isna().to_numpy()[idx]
    z=np.load(ROOT/f'p94_work/geo_{seed}_{f}.npz');G,F=z['G'],z['F'];assert np.array_equal(idx,z['idx'])
    ref=pd.read_csv(ROOT/f'p93_work/portable/oof_{seed}.csv').set_index('idx').loc[idx]
    pred={k:ref[k].to_numpy() for k in ['T4','P92','P93','P93_CDF','P93_AUX']}
    allF=np.zeros((len(idx),3,len(GRID)))
    for a,b in GroupKFold(5).split(p,groups=g):
        Fi,N,H=build_cdfs(X[a],S[a],E[a],L[a],V[a],take(t,a),take(s,a),y[a],p[a],
                   X[b],S[b],E[b],L[b],V[b],take(t,b),take(s,b),p[b],G[a],F[a],G[b],F[b])
        assert np.allclose(median(Fi),pred['P93_CDF'][b],rtol=0,atol=1e-7),np.max(np.abs(median(Fi)-pred['P93_CDF'][b]))
        allF[b]=np.stack([Fi,N,H],axis=1)
        r=blends(Fi,N,H,pred['P93_AUX'][b],miss[b])
        for k,v in r.items():pred.setdefault(k,np.zeros(len(y)))[b]=v
    np.savez_compressed(ROOT/f'p94_work/cdf_pool_{seed}_{f}.npz',idx=idx,cdf=allF.astype('float32'))
    pd.DataFrame(dict(idx=idx,y=y,fold=f,**pred)).to_csv(ROOT/f'p94_work/pool_{seed}_{f}.csv',index=False)
    print(seed,f,' '.join(f'{k}={np.abs(v-y).mean():.4f}' for k,v in pred.items()),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=5) as ex:list(ex.map(run,[(s,f) for s in [84471613,84471614] for f in range(1,6)]))
