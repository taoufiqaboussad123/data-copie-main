"""P101: build a reference-only P100-like calibration anchor using archived
inner predictions of spatial fields plus cross-fitted LAD/hard experts.
Calibrate the relative odds of the reconstructed conditional CDF, rather than
globally shifting a point prediction. Historical features not fully nested.
"""
import os,sys
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'p99_work'));sys.path.insert(0,str(ROOT/'p100_work'))
from structural import *
from calibration import GRID,CUTS,median,from_quant
from calibrate_hedonic import get_hed,compact
from residual import proxies,smooth_lad
from hard import local_lad
from scipy.special import logit
from risk import fit_side

def masks(t):
    f=t.price_firm.eq(1).to_numpy();p=t.seller_type.eq('private').to_numpy();m=t.km.isna().to_numpy()
    return f,~f&~p,~f&p&~m,~f&p&m
def ref_proxy(tr,C,p,M,N,G,H,F,r,S,T):
    E=compact(H,M);j=np.r_[np.arange(11),np.arange(11,N.shape[1],6),np.arange(12,N.shape[1],6),np.arange(13,N.shape[1],6)]
    compactx=np.c_[C[:,:37],M,E,F];rich=np.c_[C,M,N[:,j],G,E,F]
    y=tr.discount.to_numpy();b=proxies(r,tr,p)['proxy'];firm,dealer,priv,miss=masks(tr)
    # approximate P99 structure, not a reconstruction of P99: P97 proxy and
    # its inner spatial specialist. Crossfit further PRESSURE and HARD updates.
    b99=b+.4*priv*(S-b)
    P=np.zeros(len(tr));R=np.zeros(len(tr))
    for a,z in GroupKFold(4).split(tr,groups=tr.seller_id):
        P[z]=smooth_lad(compactx[a],y[a],b[a],compactx[z],b99[z],'relative',.10,1.)
        R[z]=local_lad(rich[a],rich[z],C[a],C[z],y[a],b[a],b99[z],tr.iloc[a],tr.iloc[z],0.,'tail')
    p100=np.maximum(0,b99+(.3*priv+.2*dealer)*(P-b99)+.25*priv*(T-b99)+.15*miss*(R-b99))
    return {'p97':b,'p99':b99,'p100':p100,'pressure':P,'hard':R,'oldfield':S,'newfield':T}
def build(tr,q,C,D,M,Mq,N,Nq,G,Gq,H,Hq,F,Fq,ref,query):
    E,Eq=compact(H,M),compact(Hq,Mq)
    k=np.r_[np.arange(11),np.arange(11,N.shape[1],6),np.arange(12,N.shape[1],6),np.arange(13,N.shape[1],6)]
    # Match semantics of reference proxies and query expert predictions. Query
    # expert values come from each corresponding external fold, never labels.
    def extra(z):
        p=z['p100'];pr=np.column_stack([z[k] for k in ['p97','p99','pressure','hard','oldfield','newfield']])
        return np.c_[p,pr,pr-p[:,None],np.std(pr,axis=1),np.mean(pr==0,axis=1),np.mean(pr<=.3,axis=1),np.ptp(pr,axis=1)]
    A=np.c_[C[:,:37],M,E,F,extra(ref)];B=np.c_[D[:,:37],Mq,Eq,Fq,extra(query)]
    ar,br,_,_=raw_design(tr,q)
    U=np.c_[A,N[:,k],G,ar];V=np.c_[B,Nq[:,k],Gq,br]
    return A,B,U,V
def base_cdf(C,p,style):
    # The surrogate C includes zero/low probabilities and 9 conditional tail
    # quantiles at columns 14:16 and 16:25 respectively.
    p0=np.clip(C[:,14],.002,.998);low=np.maximum(p0,np.clip(C[:,15],.002,.998))
    qq=np.maximum.accumulate(np.maximum(.301,C[:,16:25]),axis=1)
    F=from_quant(p0,low,qq,45.)
    b=np.array([np.interp(p[i],GRID,F[i]) for i in range(len(p))])
    log=logit(np.clip(F,.001,.999));off=logit(np.clip(b,.02,.98))
    # Keep valid atom masses when anchor already identifies them. Otherwise
    # align CDF odds to anchor. Both approaches evaluated.
    if style=='atom':
        off=np.where((p==0)&(p0>=.5),0.,np.where((p==.3)&(p0<.5)&(low>=.5),0.,off))
    return log-off[:,None]
def offset_fit(A,B,C,D,y,p,pq,style,lam,focus):
    U=base_cdf(C,p,style);V=base_cdf(D,pq,style)
    gidx=np.array([np.argmin(abs(GRID-v)) for v in CUTS]);base=U[:,gidx]
    # 19 fixed CDF thresholds, plus train/query atom-aware learned corrections
    im=SimpleImputer(strategy='median',keep_empty_features=True);a=im.fit_transform(A);b=im.transform(B);sc=StandardScaler().fit(a)
    a=np.c_[np.ones(len(a)),np.clip(sc.transform(a),-4,4)];b=np.c_[np.ones(len(b)),np.clip(sc.transform(b),-4,4)]
    n,j=a.shape
    # correction can vary across CDF threshold via smooth low-rank interactions
    # Shared main effects + a smaller set of threshold-varying coefficients.
    jj=np.r_[0:17,j-6:j];aa=a[:,jj];bb=b[:,jj];k=aa.shape[1]
    def basis(t):
        lt=np.log1p(t)/2
        return np.column_stack([lt-1.0,np.maximum(lt-1.,0),(t==0).astype(float),(t==.3).astype(float)])
    H,Hq=basis(CUTS),basis(GRID);m=H.shape[1]
    dist=(CUTS[None,:]-p[:,None])/np.maximum(2.,1+p[:,None]);target=y[:,None]<=CUTS[None,:]
    W=np.broadcast_to(np.ones_like(base),base.shape).copy()
    if focus:W*=.25+1.5*np.exp(-abs(base)*.8)
    W[:,:2]*=1.6;W/=W.sum()
    pen=np.ones(j);pen[0]=.02
    def unpack(w):return w[:j],w[j:j+k*m].reshape(k,m),w[-2:]
    def fun(w):
        beta,h,g=unpack(w);eta=base+(a@beta)[:,None]+(aa@h)@H.T+g[0]*base+g[1]*np.tanh(dist)
        loss=np.sum(W*(np.logaddexp(0,eta)-target*eta))+lam*(pen@beta**2)+.12*np.sum(h*h)+.15*(g@g)
        d=W*(expit(eta)-target)
        return loss,np.r_[a.T@d.sum(1)+2*lam*pen*beta,((aa.T@d)@H+.24*h).ravel(),np.sum(d*base)+.3*g[0],np.sum(d*np.tanh(dist))+.3*g[1]]
    o=minimize(fun,np.zeros(j+k*m+2),jac=True,method='L-BFGS-B',options={'maxiter':250,'ftol':1e-9})
    beta,h,g=unpack(o.x);distq=(GRID[None,:]-pq[:,None])/np.maximum(2.,1+pq[:,None])
    z=V+(b@beta)[:,None]+(bb@h)@Hq.T+g[0]*V+g[1]*np.tanh(distq)
    return median(np.maximum.accumulate(expit(z),axis=1))
def risk(A,B,C,D,y,p,pq,style):
    l=fit_side(A,y,p,B,pq,-1,style,'small');h=fit_side(A,y,p,B,pq,1,style,'small')
    B=np.c_[pq,l[0],h[0]];Dist=np.c_[np.zeros(len(pq)),l[1],h[1]];R=np.c_[np.zeros(len(pq)),l[2],h[2]];out={}
    for lam in [.06,.10,.15]:
        cost=(R+lam)*Dist;out[lam]=B[np.arange(len(pq)),np.argmin(cost,axis=1)]
    return out
def experts(tr,q,C,p,D,pv,M,Mq,N,Nq,G,Gq,H,Hq,F,Fq,r,S,T,Q,names=None):
    y=tr.discount.to_numpy();ref=ref_proxy(tr,C,p,M,N,G,H,F,r,S,T)
    A,B,U,V=build(tr,q,C,D,M,Mq,N,Nq,G,Gq,H,Hq,F,Fq,ref,Q)
    p=ref['p100'];pq=Q['p100'];out={}
    for style in ['atom','align']:
        for lam in [.035,.10]:
            out[f'offset_{style}_{lam}']=offset_fit(A,B,C,D,y,p,pq,style,lam,True)
    for key,a,b in [('compact',A,B),('rich',U,V)]:
        for kind in ['relative','tail']:
            out[f'{key}_lad_{kind}']=smooth_lad(a,y,p,b,pq,kind,.10,1.)
    for style in ['tail','rel']:
        for lam,res in risk(A,B,C,D,y,p,pq,style).items():out[f'risk_{style}_{lam}']=res
    return out,ref
def run(job):
    import time
    s,f=job;t=time.time();d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv]
    N,Nq,_,_=get_transfer(s,f,it,iv);G,Gq=get_geo(s,f,it,iv);H,Hq=get_hed(s,f,it,iv)
    a=np.load(ROOT/f'p100_work/pressure_features_{s}_{f}.npz');assert np.array_equal(a['it'],it) and np.array_equal(a['iv'],iv);F,Fq=a['F'],a['Fq']
    a=np.load(ROOT/f'p100_work/fieldgate_ref_{s}_{f}.npz');assert np.array_equal(a['it'],it);S,T=a['S'],a['T']
    a=np.load(ROOT/f'p97_work/refpred_v2_calibrated_{s}_{f}.npz');assert np.array_equal(a['idx'],it);r={k:a[k] for k in a.files if k!='idx'}
    ref=pd.read_csv(ROOT/f'deliverables/P100/oof_{s}.csv').set_index('idx').loc[iv];old=pd.read_csv(ROOT/f'deliverables/P99/oof_{s}.csv').set_index('idx').loc[iv];assert np.array_equal(q.id,ref.id) and np.array_equal(q.id,old.id)
    Q={'p97':ref.P97.to_numpy(),'p99':ref.P99.to_numpy(),'p100':ref.P100.to_numpy(),'pressure':ref['pressure::compact_lad_relative'].to_numpy(),'hard':ref['hard::rich_lad_0.0_tail'].to_numpy(),'oldfield':old['geofield::raw_3_0.02'].to_numpy(),'newfield':ref['converge2500::field_four_2500'].to_numpy()}
    out,pr=experts(tr,q,C,p,D,pv,M,Mq,N,Nq,G,Gq,H,Hq,F,Fq,r,S,T,Q)
    np.savez_compressed(ROOT/f'p101_work/anchorcal_ref_{s}_{f}.npz',it=it,**pr)
    res=pd.DataFrame(dict(idx=iv,fold=f,y=q.discount.to_numpy(),P100=ref.P100.to_numpy(),**out));res.to_csv(ROOT/f'p101_work/anchorcal_{s}_{f}.csv',index=False)
    print(s,f,round(time.time()-t,1),'proxy MAEs',abs(tr.discount-pr['p97']).mean(),abs(tr.discount-pr['p100']).mean(),sorted((abs(res.y-(.8*res.P100+.2*v)).mean(),k) for k,v in out.items())[:5],flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as ex:list(ex.map(run,[(s,f) for s in SEEDS for f in range(1,6)]))
