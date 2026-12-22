"""P111 true nested response-space CDF calibration, archived P110 inner raw distributions."""
import os,sys,time,json
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'deliverables/P110'))
from p110_fresh_cdf import *
from concurrent.futures import ProcessPoolExecutor
D=ROOT/'p111_work';OUT=ROOT/'deliverables/P111'
KEYS=['p0','pm','q','lo','hi','amount']
def read_archive(f):
    p=D/f'p110_import/p110_fresh_group{f}'
    with np.load(p/'fresh_cdf.npz',allow_pickle=False) as z: ext={k:z[k] for k in z.files}
    it,iv=ext['it'],ext['iv'];zq={k:ext['raw_'+k] for k in KEYS}
    zi={k:np.full((len(it),)+zq[k].shape[1:],np.nan) for k in KEYS}
    ind={x:j for j,x in enumerate(it)}
    seen=np.zeros(len(it),bool)
    for j in range(1,4):
        with np.load(p/f'inner_{j}.npz',allow_pickle=False) as b:
            pos=np.array([ind[x] for x in b['idx']]);assert not seen[pos].any();seen[pos]=1
            for k in KEYS:zi[k][pos]=b[k]
    assert seen.all() and all(np.isfinite(a).all() for a in zi.values())
    return it,iv,zi,zq,ext

def grid_fast(v,u,grid=GRID):
    ans=[]
    for a,b in zip(np.array_split(v,max(1,(len(v)+127)//128)),np.array_split(u,max(1,(len(u)+127)//128))):
        k=np.sum(a[:,:,None]<=grid[None,None,:],axis=1)-1
        n=a.shape[1];p=np.clip(k,0,n-1);q=np.minimum(p+1,n-1)
        x=a[np.arange(len(a))[:,None],p];y=a[np.arange(len(a))[:,None],q]
        l=b[np.arange(len(a))[:,None],p];r=b[np.arange(len(a))[:,None],q]
        h=np.divide(grid[None,:]-x,y-x,out=np.zeros_like(l),where=y>x)
        ans.append(np.where(k<0,0.,np.where(k>=n-1,1.,l+h*(r-l))))
    F=np.concatenate(ans)
    assert np.isfinite(F).all() and (np.diff(F,axis=1)>=-1e-9).all()
    return F

def raw_logit(F,a,b):
    return a[:,None]+b[:,None]*logit(np.clip(F,EPS,1-EPS))

def design_extra(A,B,tr,q):
    va=lambda d:np.c_[d.seller_type.eq('dealer'),d.price_firm.eq(1),d.km.isna(),d.reg_year.le(2007)].astype(float)
    f,g=va(tr),va(q)
    # Shared core intercept deviations with shrinkage, no separate rare-group fits.
    return np.c_[A,*[A[:,1:26]*.5*(f[:,j,None]-.5) for j in range(4)]],np.c_[B,*[B[:,1:26]*.5*(g[:,j,None]-.5) for j in range(4)]]

def fit_offset(A,B,F,y,a,b,qa,qb,mode):
    Z=raw_logit(F,a,b)[:,:-1];Y=(y[:,None]<=GRID[:-1][None,:]+1e-10).astype(float)
    w=np.diff(GRID)[None,:]
    if mode=='focus':
        # Nonnegative response length * confidence focus from reference-only raw CDF.
        w=w*(.25+np.exp(-((expit(Z)-.5)/.22)**2));w=w/w.sum()
        lam=.025
    else:
        # Integrate smooth version of absolute disagreement over threshold decisions,
        # measured in the ORIGINAL discount units. Remove edge masses with fixed CDF
        # (they contribute constant loss, zero gradient).
        w=np.broadcast_to(w,Z.shape)/len(A)
        lam=.15
    W=w*((F[:,:-1]>EPS)&(F[:,:-1]<1-EPS))
    reg=np.full(A.shape[1],lam);reg[0]=lam*.08
    def objective(delta):
        L=Z+(A@delta)[:,None]
        if mode=='focus':
            p=expit(L);l=np.logaddexp(0,L)-Y*L;g=p-Y
        else:
            p=expit(L/.25);l=Y*(1-p)+(1-Y)*p;g=(1-2*Y)*p*(1-p)/.25
        loss=np.sum(W*l)+reg@(delta*delta)
        grad=A.T@np.sum(W*g,axis=1)+2*reg*delta
        return float(loss),grad
    z=np.zeros(A.shape[1]);r=minimize(objective,z,jac=True,method='L-BFGS-B',options=dict(maxiter=200,ftol=1e-9))
    da=B@r.x
    assert np.isfinite(da).all()
    return qa+da,qb,dict(success=bool(r.success),nit=int(r.nit),loss=float(r.fun),init_loss=objective(z)[0],shift_abs_mean=float(np.abs(da).mean()))

def job(f):
    t=time.time();d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,zi,zq,ext=read_archive(f);tr,q=d.iloc[it],d.iloc[iv];y=tr.discount.to_numpy()
    assert not set(tr.seller_id)&set(q.seller_id)
    A,B=contextual(tr,q,zi,zq)
    # Re-fit P110 solely from inner OOF to obtain both reference and query logit maps.
    a,b,meta=calibrate(A,np.r_[A,B],ext['pit_left'],ext['pit_right'])
    ar,br=a[:len(it)],b[:len(it)];aq,bq=a[len(it):],b[len(it):]
    # Archived P110 remains the reference, not a potentially numerically different replay.
    delta=float(max(np.max(abs(aq-ext['a_context'])),np.max(abs(bq-ext['b_context']))))
    assert delta<.025, f'P110 calibration replay discrepancy {delta}'
    V,U2=knots(zi,ext['levels']);F=grid_fast(V,U2)
    v,u=knots(zq,ext['levels']);fq=grid_fast(v,u);assert np.max(abs(fq-ext['F_raw']))<1e-9
    with np.load(ROOT/f'p106_work/group_cdf_{f}.npz',allow_pickle=False) as z:
        assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv);F106=z['pool_control'].astype(float)
    r=pd.read_csv(D/f'p110_import/p110_fresh_group{f}/oof.csv')
    assert np.array_equal(r.idx,iv) and np.array_equal(r.id,q.id) and np.allclose(r.y,q.discount)
    out={};cdf={};metas={'P110_replay_max_abs':delta,'P110_replay':meta}
    AE,BE=design_extra(A,B,tr,q)
    for label,X,W,mode in [('focus',A,B,'focus'),('risk',A,B,'risk'),('risk_interact',AE,BE,'risk')]:
        # Learn offset relative to replayed base fit; apply the same offset to archived
        # query base intercept to avoid changing historical P110 numerically.
        aa,bb,rep=fit_offset(X,W,F,y,ar,br,aq,bq,mode)
        aa=ext['a_context']+(aa-aq);bb=ext['b_context']
        pred=quant(v,u,expit(-aa/bb));Fc=apply(fq,aa,bb)
        out[label]=pred;out[label+'_pool']=median(.5*(F106+Fc))
        cdf[label]=Fc.astype('float32');metas[label]=rep
    for k,p in out.items():r[k]=p
    r.to_csv(D/f'group_{f}.csv',index=False)
    np.savez_compressed(D/f'cdf_{f}.npz',it=it,iv=iv,grid=GRID,**cdf)
    metas['seconds']=time.time()-t;(D/f'fit_{f}.json').write_text(json.dumps(metas,indent=2))
    print(f,round(metas['seconds'],1),delta,{k:round(float(abs(r.y-r[k]).mean()),6) for k in ['fresh_context_P106_pool',*out]},flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as ex:list(ex.map(job,range(1,6)))
