from structural import *
from calibrate_transfer import weight_ord
from tail_specialist import fit_distribution
from residual import ordinal,smooth_lad,proxies
from scipy.stats import rankdata
import time

def get_hed(s,f,it,iv):
    zz=[np.load(ROOT/f'p99_work/hedonic_{s}_{f}_{k}.npz') for k in range(5)]
    ii=np.concatenate([z['iv'] for z in zz[:4]]);o=np.argsort(ii);assert np.array_equal(ii[o],it) and np.array_equal(zz[4]['iv'],iv)
    return np.concatenate([z['H'] for z in zz[:4]])[o],zz[4]['H']
def compact(H,M):
    # across kernel priors: robust consensus and sensitivity, not an arbitrary best price model
    rp=H[:,:36:4];rn=H[:,1:36:4];dr=H[:,2:36:4];pr=H[:,3:36:4]
    out=np.c_[np.median(rp,axis=1),np.mean(rp,axis=1),np.std(rp,axis=1),np.median(rn,axis=1),np.std(rn,axis=1),np.median(dr,axis=1),
       np.median(pr,axis=1),rp[:,1],rp[:,4],rp[:,7],rn[:,1],rn[:,4],rn[:,7],dr[:,1],dr[:,4],dr[:,7],H[:,36:],
       rp[:,4]-M[:,0],rn[:,4]-M[:,5],np.median(rp,axis=1)-M[:,0]]
    return out
def experts(C,D,M,Mq,N,Nq,G,Gq,H,Hq,tr,q,p,pv,T4,P98,r):
    y=tr.discount.to_numpy();anchor=.5*(T4+P98)
    k=np.r_[np.arange(11),np.arange(11,N.shape[1],6),np.arange(12,N.shape[1],6),np.arange(13,N.shape[1],6)]
    E=compact(H,M);Eq=compact(Hq,Mq);A=np.c_[C[:,:37],M,N[:,k],E,G];B=np.c_[D[:,:37],Mq,Nq[:,k],Eq,Gq]
    out={}
    for key,X,V in [('market',A,B),('compact',np.c_[C[:,:37],M,E],np.c_[D[:,:37],Mq,Eq]),('geo_full',np.c_[C,M,N[:,k],G,H],np.c_[D,Mq,Nq[:,k],Gq,Hq])]:
        for w in [1.,4.]:
            out[key+'_ord_'+str(w)]=weight_ord(X,y,p,V,pv,anchor,w)
            out[key+'_log_'+str(w)]=median(fit_distribution(X,y,p,V,pv,'log',weight=w,lam=.06))
    X=np.c_[C,M,N[:,k],G,E];V=np.c_[D,Mq,Nq[:,k],Gq,Eq]
    for name,pa in proxies(r,tr,p).items():
        for style in ['tail','relative']:
            for w in [1.,4.]:
                out[f'resid_{name}_{style}_{w}']=ordinal(X,y,pa,V,P98,style,w)
            out[f'lad_{name}_{style}']=smooth_lad(X,y,pa,V,P98,style,.10,1.)
    return out
def run(job):
    s,f=job
    while not all((ROOT/f'p99_work/hedonic_{s}_{f}_{k}.npz').exists() for k in range(5)):time.sleep(1)
    d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv];N,Nq,_,_=get_transfer(s,f,it,iv);G,Gq=get_geo(s,f,it,iv)
    H,Hq=get_hed(s,f,it,iv)
    z=np.load(ROOT/f'p97_work/refpred_v2_calibrated_{s}_{f}.npz');assert np.array_equal(z['idx'],it);r={k:z[k] for k in z.files if k!='idx'}
    b=pd.read_csv(ROOT/f'deliverables/P98/oof_{s}.csv').set_index('idx').loc[iv];assert np.array_equal(q.id,b.id)
    res=experts(C,D,M,Mq,N,Nq,G,Gq,H,Hq,tr,q,p,pv,T4,b.P98.to_numpy(),r)
    o=pd.DataFrame(dict(idx=iv,fold=f,y=q.discount.to_numpy(),P98=b.P98.to_numpy(),old_price_err=abs(Mq[:,0]),new_price_err=abs(np.median(Hq[:,:36:4],axis=1)),**res));o.to_csv(ROOT/f'p99_work/hedcal_{s}_{f}.csv',index=False)
    print(s,f,'price',o.old_price_err.mean(),o.new_price_err.mean(),'best',sorted((abs(o.y-(.75*o.P98+.25*v)).mean(),k) for k,v in res.items())[:3],flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as ex:list(ex.map(run,[(s,f) for s in SEEDS for f in range(1,6)]))
