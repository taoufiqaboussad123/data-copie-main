"""Direct model integration into P103T selected experts (not a P99 delta)."""
import sys,os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import importlib.util,json
R=Path(__file__).resolve().parents[1];D=R/'p138_work';O=R/'deliverables/P138'
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
core=load('p114_core',R/'p114_work/run.py');s=load('p133_core',R/'p133_work/run.py');cal=s.cal;gv=core.gv;rr=core.rr
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from concurrent.futures import ProcessPoolExecutor
def extra(tr,q,it,iv,seed,pr,pq):
    zi,zq,levels=core.read_p110(seed,it,iv);A,B=cal.contextual(tr,q,zi,zq)
    with np.load(R/f'p132_work/cdf_{seed}.npz') as z:
        assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv);M=z['meta'].astype(float)
    Y=(tr.discount.to_numpy()[:,None]<=cal.CUT+1e-10).astype(float);res=Y-M
    X=s.features(tr,tr,A,A,res);Z=s.features(tr,q,A,B,res)
    W=np.r_[np.diff(cal.CUT),2.][None,:]*(.30+np.exp(-((M-.5)/.22)**2));g=s.solve(X,res,W,s.PRIOR,.0007);c=np.tile(g,(4,1));rg=s.regime(tr);rq=s.regime(q)
    for j in range(4):
        i=rg==j
        if i.sum()>=100:c[j]=s.solve(X[i],res[i],W[i],g,.002)
    a=np.einsum('nkj,nj->nk',X,c[rg]);b=np.einsum('nkj,nj->nk',Z,c[rq])
    def design(F,p,d):
        ks=np.maximum(0,p[:,None]+(1+p[:,None])*np.array([-.50,-.25,0.,.25,.50]))
        C=np.vstack([np.interp(k,cal.CUT,r) for k,r in zip(ks,F)])
        J=F[:,[np.argmin(abs(cal.CUT-t)) for t in [0.,.3,2.,5.,8.,12.,16.,20.]]]
        return np.c_[C,J]
    a,b=design(a,pr,tr),design(b,pq,q);sc=StandardScaler().fit(a)
    return .65*np.clip(sc.transform(a),-4,4),.65*np.clip(sc.transform(b),-4,4),dict(global_weights=g.tolist(),regime=c.tolist())
def job(seed):
    d=core.d;f=1;s0=seed
    it,iv,C,pp,D0,pv,M,Mq,T4=gv.cached_arrays(seed,f,d);tr,q=d.iloc[it],d.iloc[iv]
    H,Hq=gv.get_hed(seed,f,it,iv);E,Eq=gv.compact(H,M),gv.compact(Hq,Mq)
    with np.load(R/f'p100_work/pressure_features_{seed}_{f}.npz') as z:
        assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv);F,Fq=z['F'],z['Fq']
    with np.load(R/f'p101_work/anchorcal_ref_{seed}_{f}.npz') as z:
        assert np.array_equal(z['it'],it);pr=z['p100']
    with np.load(R/'p103_work/market_all_graph.npz') as z:G,Gq=z['train'][it],z['train'][iv]
    with np.load(R/'p103_work/market_manifold_all.npz') as z:A,B=z['train'][it],z['train'][iv]
    b=core.read_csv(R/f'deliverables/P104/oof_P104_{seed}.csv',iv,q);assert np.array_equal(b.id,q.id)
    pq=b.P100.to_numpy();plus=b.P102_plus.to_numpy();y=tr.discount.to_numpy()
    ea=core.read_csv(R/f'p103_work/varying_{seed}_{f}.csv',iv,q)['vary1_relative_0.06_1.0_0'].to_numpy()
    eb=core.read_csv(R/f'p103_work/manifold_{seed}_{f}.csv',iv,q)['graph_hedonic_lad_relative'].to_numpy()
    firm=core.read_csv(R/f'p103_work/nested_{seed}_{f}.csv',iv,q).expert_0.to_numpy()
    forest=core.read_csv(R/f'p103_work/forest_{seed}_{f}.csv',iv,q)['relative_cdf5_risk_0.0'].to_numpy()
    risk=core.read_csv(R/f'p104_work/risk_{seed}_{f}.csv',iv,q);ridge=risk['ridge150_0.08'].to_numpy();tree=risk['tree3_0.16'].to_numpy()
    Z,W=gv.design(tr,q,C,D0,M,Mq,E,Eq,F,Fq,G,Gq,True);X=np.c_[C[:,:37],M,E,F,G,A];V=np.c_[D0[:,:37],Mq,Eq,Fq,Gq,B]
    da=gv.fit(tr,q,C,D0,pr,pq,Z,W,'relative',.06,1.,False);pb=rr.smooth_lad(X,y,pr,V,pq,'relative',.10,1.)
    pb2,_=core.manifold_fit(X,y,pr,V,pq);o103,o104=core.route(q,plus,firm,da,pb,forest,ridge,tree)
    err={k:float(np.max(abs(a-b))) for k,a,b in [('varying',da,ea),('manifold',pb,eb),('manifold_reimplementation',pb2,pb),('P103T',o103,b.P103T),('P104T',o104,b.P103T_P104)]}
    print(seed,'parity',err,flush=True);assert max(err.values())<=1e-8
    aa,bb,rep=extra(tr,q,it,iv,seed,pr,pq)
    aug_a=gv.fit(tr,q,C,D0,pr,pq,np.c_[Z,aa],np.c_[W,bb],'relative',.06,1.,False)
    aug_b,_=core.manifold_fit(X,y,pr,V,pq,aa,bb)
    _,pa=core.route(q,plus,firm,aug_a,eb,forest,ridge,tree)
    _,pb3=core.route(q,plus,firm,ea,aug_b,forest,ridge,tree)
    _,pc=core.route(q,plus,firm,aug_a,aug_b,forest,ridge,tree)
    o=pd.DataFrame(dict(seed=seed,idx=iv,id=q.id.to_numpy(),fold=f,y=q.discount.to_numpy(),seller_id=q.seller_id.to_numpy(),P104T=b.P103T_P104.to_numpy(),varying_ctrl=da,varying_aug=aug_a,manifold_ctrl=pb,manifold_aug=aug_b,dealer_only=pa,private_only=pb3,both=pc))
    o.to_csv(D/f'pilot_{seed}.csv',index=False);(D/f'fit_{seed}.json').write_text(json.dumps({'parity':err,**rep},indent=2))
    print(seed,{k:float(abs(o.y-o[k]).mean()) for k in ['P104T','dealer_only','private_only','both']},flush=True)
    return o
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as ex:o=pd.concat(list(ex.map(job,core.SEEDS)),ignore_index=True)
    o.to_csv(O/'P138_OOF.csv',index=False);rows=[]
    for scope,z in [('pooled',o),*list(o.groupby('seed'))]:
        for k,c in [('varying_aug','varying_ctrl'),('manifold_aug','manifold_ctrl'),('dealer_only','P104T'),('private_only','P104T'),('both','P104T')]:
            g=abs(z.y-z[c])-abs(z.y-z[k]);lo,hi=core.ci(z,g)
            rows.append(dict(scope=scope,model=k,control=c,n=len(z),n_unique=z.idx.nunique(),mae=abs(z.y-z[k]).mean(),control_mae=abs(z.y-z[c]).mean(),gain=g.mean(),ci_lo=lo,ci_hi=hi))
    a=pd.DataFrame(rows);a.to_csv(O/'P138_RESULTS.csv',index=False);print(a.to_string(index=False),flush=True)
