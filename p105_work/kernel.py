"""P105: regularized nonlinear additive and interaction kernels for quantile
correction. Landmark vocabulary entirely reference-derived; no query targets.
Different from kNN/local median: globally fitted penalized spline in feature
space, with three distinct similarities and their tensor interactions."""
import os,sys,time,argparse
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for p0 in ['p99_work','p100_work','p101_work','p102_work','p103_work','p104_work']:sys.path.insert(0,str(ROOT/p0))
from structural import *
from calibrate_hedonic import get_hed,compact
from scipy.linalg import eigh
from sklearn.metrics.pairwise import euclidean_distances
from temporal import features
from run import prox
from risk_gate import base_features

def embed(a,b,n=160,seed=105):
    im=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True);a=im.fit_transform(a);b=im.transform(b);ss=StandardScaler().fit(a)
    a=np.clip(ss.transform(a),-4,4);b=np.clip(ss.transform(b),-4,4)
    rng=np.random.default_rng(seed);k=rng.choice(len(a),min(n,len(a)),False);anchor=a[k]
    dis=euclidean_distances(a,anchor,squared=True);disc=euclidean_distances(anchor,anchor,squared=True);disq=euclidean_distances(b,anchor,squared=True)
    scale=np.median(dis[dis>1e-8]);u,v=[],[]
    for w in [.35,1.3]:
        K=np.exp(-disc/(scale*w));eig,E=eigh(K);mask=eig>.025
        W=E[:,mask]/np.sqrt(eig[mask]);u.append(np.exp(-dis/(scale*w))@W);v.append(np.exp(-disq/(scale*w))@W)
    return np.column_stack(u),np.column_stack(v)

def fit(X,V,y,p,pq,lam,mode):
    a=np.c_[np.ones(len(X)),X];b=np.c_[np.ones(len(V)),V]
    # Optimize smoothed ORIGINAL MAE, relative step is merely parameterization.
    s=1+.25*p if mode=='rel' else np.ones(len(p));sq=1+.25*pq if mode=='rel' else np.ones(len(pq))
    z=(y-p)/s;w=s/s.mean();pen=np.ones(a.shape[1]);pen[0]=.03
    def fun(beta):
        r=z-a@beta;g=np.sqrt(r*r+.055**2)
        return np.mean(w*g)+lam*(pen@beta**2),-a.T@(w*r/g)/len(y)+2*lam*pen*beta
    opt=minimize(fun,np.zeros(a.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':160,'ftol':1e-9})
    return np.maximum(0,pq+sq*(b@opt.x))
def predict(tr,q,C,D,M,Mq,H,Hq,F,Fq,G,Gq,A,B,p,E,pI,pT,R,S):
    _,_,U,W=base_features(tr,q,C,D,M,Mq,H,Hq,F,Fq,G,Gq,A,B);pr=prox(tr,U,p,E)
    a,b,ca,cb=raw_design(tr,q)
    # Features grouped into market/condition, negotiation context, and prior distribution.
    groups=[(np.c_[a[:,[0,1,2,3,4,6,18,19,20,21,27]],M[:,:15],G[:,[0,1,2,3,4,5,25,26,27,28,29,30,50,51,52,53,54,55,75,76,77,78]],R[:,::4]],np.c_[b[:,[0,1,2,3,4,6,18,19,20,21,27]],Mq[:,:15],Gq[:,[0,1,2,3,4,5,25,26,27,28,29,30,50,51,52,53,54,55,75,76,77,78]],S[:,::4]]),
           (np.c_[a[:,[6,7,8,9,10,11,12,13,14,15,16,17,22,23,24]],F[:,:17],A[:,:15]],np.c_[b[:,[6,7,8,9,10,11,12,13,14,15,16,17,22,23,24]],Fq[:,:17],B[:,:15]]),
           (C[:,:37],D[:,:37])]
    parts=[embed(x,z,n=128,seed=105+i) for i,(x,z) in enumerate(groups)]
    # Spatial & seller interactions of kernel components + kernel jointly over three groups.
    flags=lambda t:np.c_[t.price_firm.eq(1),t.seller_type.eq('dealer'),t.km.isna(),2019-t.reg_year>=12].astype(float)-.5
    f,g=flags(tr),flags(q)
    X=np.column_stack([x for x,_ in parts]);V=np.column_stack([z for _,z in parts])
    x,z=embed(np.column_stack([p[0] for p in groups]),np.column_stack([p[1] for p in groups]),n=160,seed=109)
    X=np.c_[X,x];V=np.c_[V,z]
    Xi=np.c_[X,*[.7*X*f[:,i,None] for i in range(f.shape[1])]];Vi=np.c_[V,*[.7*V*g[:,i,None] for i in range(g.shape[1])]]
    out={};y=tr.discount.to_numpy()
    for label,pq in [('I',pI),('T',pT)]:
        for t,x,z in [('add',X,V),('interact',Xi,Vi)]:
            for l in [.015,.06]:
                for mode in ['rel','abs']:
                    out[f'{label}_kernel_{t}_{mode}_{l}']=fit(x,z,y,pr,pq,l,mode)
    return out

def run(job):
    s,f=job;t=time.time();d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv]
    H,Hq=get_hed(s,f,it,iv);z=np.load(ROOT/f'p100_work/pressure_features_{s}_{f}.npz');assert np.array_equal(z['it'],it);F,Fq=z['F'],z['Fq']
    z=np.load(ROOT/f'p104_work/aligned_ref_{s}_{f}.npz');assert np.array_equal(z['it'],it);pr=z['p103']
    z=np.load(ROOT/f'p103_work/graph_features_{s}_{f}.npz');assert np.array_equal(z['it'],it);G,Gq=z['G'],z['Gq']
    z=np.load(ROOT/f'p102_work/fingerprint_features_{s}_{f}.npz');assert np.array_equal(z['it'],it);A,B=z['A'],z['B']
    z=np.load(ROOT/f'p104_work/risk_ref_{s}_{f}.npz');assert np.array_equal(z['it'],it);E=z['E']
    ref=pd.read_csv(ROOT/f'deliverables/P104/oof_P104_{s}.csv').set_index('idx').loc[iv];assert np.array_equal(ref.id,q.id)
    fpath=ROOT/f'p105_work/time_{s}_{f}.npz'
    if fpath.exists():
        z=np.load(fpath);assert np.array_equal(z['it'],it);R,S=z['R'],z['S']
    else:R,S=features(tr,tr),features(tr,q)
    out=predict(tr,q,C,D,M,Mq,H,Hq,F,Fq,G,Gq,A,B,pr,E,ref.P103_P104.to_numpy(),ref.P103T_P104.to_numpy(),R,S)
    res=pd.DataFrame(dict(idx=iv,fold=f,id=q.id.to_numpy(),y=q.discount.to_numpy(),I=ref.P103_P104.to_numpy(),T=ref.P103T_P104.to_numpy(),**out))
    res.to_csv(ROOT/f'p105_work/kernel_{s}_{f}.csv',index=False)
    print(s,f,round(time.time()-t,1),sorted((float(abs(res.y-(res['T']+.3*(v-res['T']))).mean()),k) for k,v in out.items() if k.startswith('T_'))[:4],flush=True)
if __name__=='__main__':
    jobs=[(s,f) for s in SEEDS for f in range(1,6) if not (ROOT/f'p105_work/kernel_{s}_{f}.csv').exists()]
    with ProcessPoolExecutor(max_workers=3) as ex:list(ex.map(run,jobs))
