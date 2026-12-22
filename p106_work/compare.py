"""P106 historical-fold exploratory comparison. New representation and
inventory summaries with matched controls. No outer query labels in fitting.
P104 anchor reference remains approximate; original CDF not recovered."""
import os,sys,time,argparse
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for pth in ['p99_work','p100_work','p101_work','p102_work','p103_work','p104_work','p105_work']:sys.path.insert(0,str(ROOT/pth))
from structural import *
from risk_gate import base_features
from calibrate_hedonic import get_hed
from anchorcal import offset_fit,base_cdf
from residual import smooth_lad
from run import prox
from representation import representation
from inventory import profile
from calibration import GRID,CUTS,median
from scipy.special import expit
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor

def neural_cal(A,B,C,D,y,p,pq,seed=106):
    # data-dependent monotone logit recalibration (positive slope) with small
    # low-rank network. Global shift learned jointly with CDF scale, not
    # unconstrained shifted independent thresholds.
    im=SimpleImputer(strategy='median',keep_empty_features=True)
    a=im.fit_transform(A);b=im.transform(B);sc=StandardScaler().fit(a)
    a=np.clip(sc.transform(a),-4,4);b=np.clip(sc.transform(b),-4,4)
    # shared regularized 48-dimensional latent projection, train-only.
    pc=PCA(n_components=min(48,a.shape[1]),svd_solver='randomized',random_state=seed).fit(a)
    a=np.clip(pc.transform(a)/np.sqrt(np.maximum(pc.explained_variance_,.5)),-5,5).astype('float32')
    b=np.clip(pc.transform(b)/np.sqrt(np.maximum(pc.explained_variance_,.5)),-5,5).astype('float32')
    cut=np.array([np.argmin(abs(GRID-v)) for v in CUTS]);base=base_cdf(C,p,'atom')[:,cut].astype('float32')
    baseq=base_cdf(D,pq,'atom');Y=(y[:,None]<=CUTS).astype('float32')
    wt=(.3+1.7*np.exp(-abs(base)*.8)).astype('float32');wt[:,:2]*=1.5
    rng=np.random.default_rng(seed);n,d=a.shape;width=20
    pars=[rng.normal(0,.7/np.sqrt(d),(d,width)).astype('float32'),np.zeros(width,'float32'),
          np.zeros((width,2),'float32'),np.zeros(2,'float32'),np.zeros((d,2),'float32')]
    m=[np.zeros_like(v) for v in pars];v=[np.zeros_like(u) for u in pars];step=0;snap={}
    for ep in range(70):
        for i in np.array_split(rng.permutation(n),int(np.ceil(n/192))):
            X=a[i];W,c,U,e,R=pars;h=np.tanh(X@W+c);z=h@U+e+X@R
            shift=z[:,0];ls=np.clip(z[:,1],-.65,.65);s=np.exp(ls)
            eta=shift[:,None]+s[:,None]*base[i]
            err=(expit(eta)-Y[i])*wt[i]/wt[i].sum()
            dz=np.c_[err.sum(1),(err*s[:,None]*base[i]).sum(1)*((z[:,1]>-.65)&(z[:,1]<.65))]
            dh=(dz@U.T)*(1-h*h)
            grads=[X.T@dh,dh.sum(0),h.T@dz,dz.sum(0),X.T@dz]
            step+=1;lr=.003*(.35+.65*(1-ep/70))
            for j in range(len(pars)):
                g=grads[j]+(.018*pars[j] if j in [2,4] else .002*pars[j])
                m[j]=.9*m[j]+.1*g;v[j]=.999*v[j]+.001*g*g
                pars[j]-=lr*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-7)
        if ep+1 in [20,45,70]:
            W,c,U,e,R=pars;z=np.tanh(b@W+c)@U+e+b@R
            eta=z[:,0,None]+np.exp(np.clip(z[:,1,None],-.65,.65))*baseq
            snap[str(ep+1)]=median(np.maximum.accumulate(expit(eta),axis=1))
    return snap

def get_inputs(s,f):
    d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv]
    H,Hq=get_hed(s,f,it,iv);z=np.load(ROOT/f'p100_work/pressure_features_{s}_{f}.npz');assert np.array_equal(z['it'],it);F,Fq=z['F'],z['Fq']
    z=np.load(ROOT/f'p104_work/aligned_ref_{s}_{f}.npz');assert np.array_equal(z['it'],it);pr=z['p103']
    z=np.load(ROOT/f'p103_work/graph_features_{s}_{f}.npz');assert np.array_equal(z['it'],it);G,Gq=z['G'],z['Gq']
    z=np.load(ROOT/f'p102_work/fingerprint_features_{s}_{f}.npz');assert np.array_equal(z['it'],it);A,B=z['A'],z['B']
    z=np.load(ROOT/f'p104_work/risk_ref_{s}_{f}.npz');assert np.array_equal(z['it'],it);E=z['E']
    X,V,U,W=base_features(tr,q,C,D,M,Mq,H,Hq,F,Fq,G,Gq,A,B);pr=prox(tr,U,pr,E)
    ref=pd.read_csv(ROOT/f'deliverables/P104/oof_P104_{s}.csv').set_index('idx').loc[iv];assert np.array_equal(ref.id,q.id)
    return d,it,iv,tr,q,C,D,X,V,U,W,pr,ref

def run(job):
    s,f=job;t=time.time()
    d,it,iv,tr,q,C,D,X,V,U,W,pr,ref=get_inputs(s,f)
    rawtr=tr.drop(columns='discount');rawq=q.drop(columns='discount');y=tr.discount.to_numpy()
    path=ROOT/f'p106_work/features_{s}_{f}.npz'
    if path.exists():
        z=np.load(path);assert np.array_equal(z['it'],it);AE,AEq,Inv,Invq=z['AE'],z['AEq'],z['Inv'],z['Invq']
    else:
        AE,AEq=representation(rawtr,rawq,seed=106,epochs=75);Inv,Invq=profile(rawtr,rawtr),profile(rawtr,rawq)
        np.savez_compressed(path,it=it,iv=iv,AE=AE,AEq=AEq,Inv=Inv,Invq=Invq)
    print(s,f,'representation ready',round(time.time()-t,1),flush=True)
    z=np.load(ROOT/'p106_work/features_all.npz');AT,ATq=z['AE'][it],z['AE'][iv];IT,ITq=z['Inv'][it],z['Inv'][iv]
    pred={}
    for mode,pq,ae,aeq,inv,invq in [('I',ref.P103_P104.to_numpy(),AE,AEq,Inv,Invq),('T',ref.P103T_P104.to_numpy(),AT,ATq,IT,ITq)]:
        for name,a,b in [('control',X,V),('ae',np.c_[X,ae],np.c_[V,aeq]),('inventory',np.c_[X,inv],np.c_[V,invq])]:
            pred[f'{mode}_{name}_relative']=smooth_lad(a,y,pr,b,pq,'relative',.10,1.)
            pred[f'{mode}_{name}_tail']=smooth_lad(a,y,pr,b,pq,'tail',.10,1.)
            pred[f'{mode}_{name}_cdf']=offset_fit(a,b,C,D,y,pr,pq,'atom',.06,True)
        # dedicated dealer head, with matched no-stock control.
        de=tr.seller_type.eq('dealer').to_numpy();dq=q.seller_type.eq('dealer').to_numpy()
        for name,a,b in [('control',X,V),('inventory',np.c_[X,inv],np.c_[V,invq])]:
            for typ in ['relative','tail']:
                v=pq.copy();v[dq]=smooth_lad(a[de],y[de],pr[de],b[dq],pq[dq],typ,.14,1.)
                pred[f'{mode}_dealer_{name}_{typ}']=v
        # Nonlinear monotone probability recalibration, controls and AE.
        for name,a,b in [('control',U,W),('ae',np.c_[U,ae],np.c_[W,aeq])]:
            for ep,val in neural_cal(a,b,C,D,y,pr,pq).items():pred[f'{mode}_neural_{name}_{ep}']=val
    res=pd.DataFrame(dict(idx=iv,fold=f,id=q.id.to_numpy(),y=q.discount.to_numpy(),I=ref.P103_P104.to_numpy(),T=ref.P103T_P104.to_numpy(),**pred))
    assert np.isfinite(res.select_dtypes('number')).all().all()
    res.to_csv(ROOT/f'p106_work/result_{s}_{f}.csv',index=False)
    print(s,f,'done',round(time.time()-t,1),sorted((float(abs(res.y-(res['T']+.3*(v-res['T']))).mean()),k) for k,v in pred.items() if k.startswith('T_'))[:4],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true');a=p.parse_args()
    path=ROOT/'p106_work/features_all.npz'
    if not path.exists():
        t=time.time();cols=lambda c:c not in ['discount','n_messages']
        tr=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=cols);q=pd.read_csv(ROOT/'artifacts/data/test.csv',usecols=cols)
        all=pd.concat([tr,q],ignore_index=True)
        AE,_=representation(all,all.iloc[:1],seed=106,epochs=75)
        Inv=profile(all,all)
        np.savez_compressed(path,AE=AE,Inv=Inv,id=all.id.to_numpy(str))
        print('transductive features ready',AE.shape,Inv.shape,round(time.time()-t,1),flush=True)
    jobs=[(s,f) for s in SEEDS for f in range(1,6)]
    jobs=[jobs[0],jobs[5]] if a.pilot else [j for j in jobs if not (ROOT/f'p106_work/result_{j[0]}_{j[1]}.csv').exists()]
    with ProcessPoolExecutor(max_workers=4) as ex:list(ex.map(run,jobs))
