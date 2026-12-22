"""P101 spatial calibration of conditional CDF log odds around P100-like
inner anchor, using smooth shared threshold-specific spatial effects.
Optimizes threshold BCE near the action, preserves atom-aware CDF inversion.
"""
import os,sys
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'p99_work'));sys.path.insert(0,str(ROOT/'p100_work'))
from structural import *
from calibration import GRID,CUTS,median
from hotspot import geom
from anchorcal import base_cdf,build
from calibrate_hedonic import get_hed,compact
CONFIGS={
 'pit_3':(3,.035,.045,1.,False),
 'pit_4':(4,.025,.035,1.,True),
 'pit_dealer':(4,.025,.035,3.,True)
}
def fit(tr,q,A,B,C,D,ref,Q,config,budget=650):
    K,lam,reg,dealerwt,mixed=config;y=tr.discount.to_numpy();p=ref['p100'];pq=Q['p100']
    a,b,g,gq,nc=geom(tr,q);n=len(y)
    # regularized conditional CDF offset in compact covariate design
    im=SimpleImputer(strategy='median',keep_empty_features=True);X=im.fit_transform(A);V=im.transform(B);sc=StandardScaler().fit(X);X=np.c_[np.ones(n),np.clip(sc.transform(X),-4,4)];V=np.c_[np.ones(len(q)),np.clip(sc.transform(V),-4,4)]
    j=X.shape[1];pen=np.ones(j);pen[0]=.04
    jj=np.r_[0:17,j-6:j];Z=X[:,jj];Zq=V[:,jj];k=Z.shape[1]
    def profile(t):
        age=(2019-t.reg_year.to_numpy(float)-10)/8;lp=normalize(t)-11
        dealer=t.seller_type.eq('dealer').to_numpy(float);firm=t.price_firm.to_numpy(float);m=t.km.isna().to_numpy(float)
        return np.c_[np.ones(len(t)),dealer,firm,m,np.clip(age,-2,2)*.7,np.clip(lp,-2,2)*.7]
    U,Uq=profile(tr),profile(q);nf=U.shape[1]
    # amplitude for intercept and a slope in log-threshold, plus separate
    # deviations at zero and 0.3. Smooth monotonic projection at inference.
    def basis(t):
        return np.column_stack([np.ones(len(t)),np.log1p(t)/2-1.,(t==0).astype(float),(t==.3).astype(float)])
    H,Hq=basis(CUTS),basis(GRID);m=H.shape[1];ng=nf*m;Pdim=ng+5
    ix=np.array([np.argmin(abs(GRID-v)) for v in CUTS]);base=base_cdf(C,p,'atom')[:,ix];baseq=base_cdf(D,pq,'atom')
    target=y[:,None]<=CUTS[None,:]
    wt=np.where(tr.seller_type.eq('dealer')&tr.price_firm.eq(0),dealerwt,1.)
    W=wt[:,None]*(.25+1.5*np.exp(-abs(base)*.8));W[:,:2]*=1.6;W/=W.sum()
    ismix=(np.arange(K)%2==1)&mixed
    def calc(w,X,Z,u,g,U,H,base):
        beta=w[:j];h=w[j:j+k*(m-1)].reshape(k,m-1);gain=w[j+k*(m-1)]
        P0=w[j+k*(m-1)+1:].reshape(nc,K,Pdim);P=P0[g]
        pos=P[:,:,ng:ng+2];ls=np.clip(P[:,:,ng+2:ng+4],-1.7,1.3);ang=P[:,:,-1];cs=np.cos(ang);sn=np.sin(ang)
        dx=u[:,None,0]-pos[:,:,0];dy=u[:,None,1]-pos[:,:,1];rx=cs*dx+sn*dy;ry=-sn*dx+cs*dy
        d=np.stack([rx,ry],axis=2)/np.exp(ls);r2=(d*d).sum(2)
        z=np.where(ismix[None,:],expit(2.5*(1-r2)),np.exp(-.5*r2));dz=np.where(ismix[None,:],5*z*(1-z),z)
        amp=np.einsum('ijkm,ik->ijm',P[:,:,:ng].reshape(len(P),K,nf,m),U)
        sf=np.sum(amp*z[:,:,None],axis=1)
        eta=(1+gain)*base+(X@beta)[:,None]+(Z@h)@H[:,1:].T+sf@H.T
        return eta,P0,P,d,z,dz,amp,ls,cs,sn,rx,ry
    def fun(w):
        eta,P0,P,d,z,dz,amp,ls,cs,sn,rx,ry=calc(w,X,Z,a,g,U,H,base)
        err=W*(expit(eta)-target)
        dh=err@H
        grad=np.zeros_like(P)
        grad[:,:,:ng]=(z[:,:,None,None]*U[:,None,:,None]*dh[:,None,None,:]).reshape(n,K,ng)
        mult=(amp*dh[:,None,:]).sum(2)*dz
        sx=np.exp(ls[:,:,0]);sy=np.exp(ls[:,:,1])
        grad[:,:,ng]=mult*(d[:,:,0]*cs/sx-d[:,:,1]*sn/sy);grad[:,:,ng+1]=mult*(d[:,:,0]*sn/sx+d[:,:,1]*cs/sy)
        grad[:,:,ng+2:ng+4]=mult[:,:,None]*d*d*((P[:,:,ng+2:ng+4]>-1.7)&(P[:,:,ng+2:ng+4]<1.3))
        grad[:,:,-1]=mult*(-d[:,:,0]*ry/sx+d[:,:,1]*rx/sy)
        dj=np.zeros_like(P0);np.add.at(dj,g,grad)
        P1=np.zeros_like(P0);P1[:,:,ng+2:ng+4]=np.log(.85);delta=P0-P1
        pj=np.r_[np.outer([.30,.9,.9,.9,1.1,1.1],[1.,2.,2.,2.]).ravel(),.08,.08,.12,.12,.10]
        beta=w[:j];h=w[j:j+k*(m-1)].reshape(k,m-1);gain=w[j+k*(m-1)]
        loss=np.sum(W*(np.logaddexp(0,eta)-target*eta))+lam*(pen@beta**2)+.12*np.sum(h*h)+.15*gain**2+reg*np.sum(pj*delta**2)/nc
        gg=np.r_[X.T@err.sum(1)+2*lam*pen*beta,((Z.T@err)@H[:,1:]+.24*h).ravel(),np.sum(err*base)+.30*gain,(dj+2*reg*pj*delta/nc).ravel()]
        return loss,gg
    rng=np.random.default_rng(101);fits=[]
    for rep in range(2):
        w=np.zeros(j+k*(m-1)+1+nc*K*Pdim);P=w[j+k*(m-1)+1:].reshape(nc,K,Pdim);P[:,:,ng+2:ng+4]=np.log(.85)
        P[:,:,0]=rng.normal(0,.18,(nc,K));P[:,:,ng:ng+2]=rng.normal(0,.7,(nc,K,2))
        if rep==0:
            for t in range(K):P[:,t,ng:ng+2]=[[0.,0.],[.8,-.5],[-.7,.8],[.8,.8]][t];P[:,t,0]=[.2,-.2,.2,-.2][t]
        o=minimize(fun,w,jac=True,method='L-BFGS-B',options={'maxiter':budget,'ftol':1e-9,'gtol':1e-5});fits.append(o)
    o=min(fits,key=lambda a:a.fun);eta,*_=calc(o.x,V,Zq,b,gq,Uq,Hq,baseq)
    return median(np.maximum.accumulate(expit(eta),axis=1)),{'converged':bool(o.success),'nit':int(o.nit),'objective':float(o.fun)}
def experts(tr,q,C,D,M,Mq,N,Nq,G,Gq,H,Hq,F,Fq,ref,Q,names=None,budget=650):
    A,B,_,_=build(tr,q,C,D,M,Mq,N,Nq,G,Gq,H,Hq,F,Fq,ref,Q);out={};diag={}
    for name in (names or CONFIGS):out[name],diag[name]=fit(tr,q,A,B,C,D,ref,Q,CONFIGS[name],budget)
    return out,diag
def run(job):
    import time,json
    s,f=job;t=time.time();d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv]
    N,Nq,_,_=get_transfer(s,f,it,iv);G,Gq=get_geo(s,f,it,iv);H,Hq=get_hed(s,f,it,iv)
    a=np.load(ROOT/f'p100_work/pressure_features_{s}_{f}.npz');assert np.array_equal(a['it'],it) and np.array_equal(a['iv'],iv);F,Fq=a['F'],a['Fq']
    a=np.load(ROOT/f'p101_work/anchorcal_ref_{s}_{f}.npz');assert np.array_equal(a['it'],it);r={k:a[k] for k in a.files if k!='it'}
    ref=pd.read_csv(ROOT/f'deliverables/P100/oof_{s}.csv').set_index('idx').loc[iv];old=pd.read_csv(ROOT/f'deliverables/P99/oof_{s}.csv').set_index('idx').loc[iv];assert np.array_equal(q.id,ref.id) and np.array_equal(q.id,old.id)
    Q={'p97':ref.P97.to_numpy(),'p99':ref.P99.to_numpy(),'p100':ref.P100.to_numpy(),'pressure':ref['pressure::compact_lad_relative'].to_numpy(),'hard':ref['hard::rich_lad_0.0_tail'].to_numpy(),'oldfield':old['geofield::raw_3_0.02'].to_numpy(),'newfield':ref['converge2500::field_four_2500'].to_numpy()}
    out,diag=experts(tr,q,C,D,M,Mq,N,Nq,G,Gq,H,Hq,F,Fq,r,Q)
    res=pd.DataFrame(dict(idx=iv,fold=f,y=q.discount.to_numpy(),P100=ref.P100.to_numpy(),**out));res.to_csv(ROOT/f'p101_work/pitfield_{s}_{f}.csv',index=False)
    (ROOT/f'p101_work/pitfield_{s}_{f}.json').write_text(json.dumps(diag,indent=2))
    print(s,f,round(time.time()-t,1),sorted((abs(res.y-(.8*res.P100+.2*v)).mean(),k) for k,v in out.items()),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as ex:list(ex.map(run,[(s,f) for s in SEEDS for f in range(1,6)]))
