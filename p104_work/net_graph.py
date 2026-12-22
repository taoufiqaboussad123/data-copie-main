"""P104: conditional realized-net-price comparables and local ask/net response.
Discount labels used only in reference pools, never query. Group-disjoint
crossfit of supervised comparable features within each outer reference.
No IDs/ seller identity predictor; same-seller exclusion everywhere.
Separate ablation with target-free P103 graph and identical correction.
"""
import os,sys,time
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for p in ['p99_work','p100_work','p101_work','p102_work','p103_work']:sys.path.insert(0,str(ROOT/p))
from structural import *
from market_graph import pack,quant
from calibrate_hedonic import get_hed,compact
from anchorcal import offset_fit
from residual import smooth_lad
from graph_varying import design as vary_design,fit as vary_fit
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
def graphnet(ref,q):
    A,C,O,G,S=pack(ref);B,D,P,H,T=pack(q)
    y=ref.discount.to_numpy(float);assert np.isfinite(y).all()
    net=A[:,4]+np.log1p(-np.clip(y,0,95)/100)
    ans=[];K=min(100,len(A))
    for lo in range(0,len(q),160):
        sl=slice(lo,min(lo+160,len(q)));u=B[sl];v=D[sl];n=len(u)
        eq=[v[:,j,None]==C[None,:,j] for j in range(C.shape[1])]
        age=u[:,0,None]-A[None,:,0];eng=u[:,1,None]-A[None,:,1]
        base=(age/4.)**2+np.minimum((eng/.65)**2,4)+2.6*(~eq[0])+2.0*(~eq[1])+.7*(~eq[2])+.6*(~eq[3])+.7*(~eq[4])+.25*(~eq[5])
        dk=u[:,2,None]-A[None,:,2];km=np.where(np.isfinite(dk),np.minimum((dk/.9)**2,5),.7*(np.isfinite(u[:,2,None])!=np.isfinite(A[None,:,2])))
        dp=u[:,4,None]-A[None,:,4];ask=np.minimum((dp/.38)**2,8)
        mr=(u[:,10,None]!=A[None,:,10]);dr=(u[:,11,None]!=A[None,:,11])
        geo=cdist(H[sl],G,'sqeuclidean');geo=2.5*(~eq[6])+np.where(eq[6],np.minimum(geo/.0008,5),0)
        same=T[sl,None]==S[None,:];rr=[]
        # comparables: static vehicle, condition, close asking price, seller/local market
        for dist in [base+.6*mr+.5*dr,base+km+.7*mr+.6*dr,base+.6*km+ask+1.0*mr+.8*dr,base*.45+.5*km+.7*ask+geo+2.2*mr+1.6*dr]:
            dist=np.where(same,np.inf,dist)
            ii=np.argpartition(dist,K-1,axis=1)[:,:K];dd=np.take_along_axis(dist,ii,axis=1)
            valid=np.isfinite(dd);mn=np.min(dd,axis=1);mn=np.where(np.isfinite(mn),mn,0)
            w=np.where(valid,np.exp(-np.maximum(dd-mn[:,None],0)/1.15),0.)
            w/=np.maximum(w.sum(1,keepdims=True),1e-9)
            Z=A[ii];p=Z[:,:,4];n0=net[ii];r=y[ii];diff=p-u[:,4,None]
            med=quant(n0,w,.5);pmed=quant(p,w,.5)
            loN=quant(n0,w,.15);hiN=quant(n0,w,.85);wid=np.maximum(hiN-loN,.035)
            # local affine regression for log net: shrink slope to asking price = 1,
            # by fitting log net minus log asking (negative transformed discount).
            kmq=np.where(np.isfinite(Z[:,:,2]-u[:,2,None]),Z[:,:,2]-u[:,2,None],0)
            X=np.stack([np.ones_like(diff),diff/.4,(Z[:,:,0]-u[:,0,None])/4,
                        (Z[:,:,1]-u[:,1,None])/.65,kmq/.9,
                        (Z[:,:,10]-u[:,10,None]),(Z[:,:,11]-u[:,11,None])],axis=2)
            gram=np.einsum('nki,nk,nkj->nij',X,w,X)+np.diag([1e-6,.15,.3,.3,.3,.2,.2])[None,:,:]
            target=n0-p;rhs=np.einsum('nki,nk,nk->ni',X,w,target)
            beta=np.linalg.solve(gram,rhs[:,:,None])[:,:,0]
            n_eff=1/np.maximum((w*w).sum(1),1e-9)
            # weighted net-price location conditional approximation, local discount
            # quantiles / atoms, and empirical difference to market ask.
            rr.append(np.c_[u[:,4]-med,u[:,4]-pmed,(u[:,4]-med)/wid,wid,
                (w*n0).sum(1)-med,(w*target).sum(1),beta[:,0],beta[:,1:],
                quant(r,w,.2),quant(r,w,.5),quant(r,w,.8),(w*r).sum(1),
                (w*(r==0)).sum(1),(w*(r<=.3)).sum(1),(w*(r>10)).sum(1),
                n_eff,mn,((w*(n0<=u[:,4,None])).sum(1))])
        out=np.column_stack(rr)
        ans.append(out)
    return np.concatenate(ans)
def crossfit(tr,q):
    # Honest reference features: each validation seller excluded, all target
    # summaries estimated from inner training rows. Full reference for query.
    A=None
    for a,b in GroupKFold(4).split(tr,groups=tr.seller_id):
        assert not set(tr.iloc[a].seller_id)&set(tr.iloc[b].seller_id)
        v=graphnet(tr.iloc[a],tr.iloc[b])
        if A is None:A=np.zeros((len(tr),v.shape[1]))
        A[b]=v
    return A,graphnet(tr,q)
def experts(tr,q,C,D,M,Mq,H,Hq,F,Fq,pr,pq,G,Gq,A,B):
    E,Eq=compact(H,M),compact(Hq,Mq);X=np.c_[C[:,:37],M,E,F];V=np.c_[D[:,:37],Mq,Eq,Fq];y=tr.discount.to_numpy()
    out={}
    for name,a,b in [('graph',G,Gq),('net',A,B),('graph_net',np.c_[G,A],np.c_[Gq,B])]:
        out[name+'_relative']=smooth_lad(np.c_[X,a],y,pr,np.c_[V,b],pq,'relative',.10,1.)
        out[name+'_tail']=smooth_lad(np.c_[X,a],y,pr,np.c_[V,b],pq,'tail',.10,1.)
        out[name+'_cdf']=offset_fit(np.c_[X,a],np.c_[V,b],C,D,y,pr,pq,'atom',.06,True)
        if name=='graph_net':
            # graph_varying designed for P103 graph blocks; append net stats to
            # base instead of changing those block indices.
            Z,W=vary_design(tr,q,C,D,M,Mq,E,Eq,np.c_[F,A],np.c_[Fq,B],G,Gq,True)
            for lam,power in [(.06,1.),(.10,.5)]:
                out[f'vary_net_{lam}_{power}']=vary_fit(tr,q,C,D,pr,pq,Z,W,'relative',lam,power,False)
    # Direct net-price quantile predictions from local price estimates, as
    # independent complement to historical prediction proxy.
    r,s,ca,cb=raw_design(tr,q);u=np.c_[r,ca,G,A];v=np.c_[s,cb,Gq,B]
    for k in ['lognet','relative']:
        if k=='lognet':
            # net logprice under the observed ask and graph market price.
            # target is concession ratio on net-price scale, with true ask offset.
            yy=-10*np.log1p(-np.clip(y,0,95)/100)
        else:
            ex=np.exp(np.clip(G[:,1],-1.1,1.1));eq=np.exp(np.clip(Gq[:,1],-1.1,1.1));yy=y*ex
        for focus in [False,True]:
            wt=np.where(tr.km.isna()|(2019-tr.reg_year>=12),2.5,1.) if focus else np.ones(len(tr))
            if k=='relative':wt/=ex
            m=HistGradientBoostingRegressor(loss='quantile',quantile=.5,max_iter=200,max_leaf_nodes=19,min_samples_leaf=25,learning_rate=.055,l2_regularization=12,random_state=104).fit(u,yy,sample_weight=wt)
            z=np.maximum(0,m.predict(v));out[f'{k}_hgb{int(focus)}']=100*(1-np.exp(-z/10)) if k=='lognet' else z/eq
    return out
def run(job):
    s,f=job;t=time.time();d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv]
    H,Hq=get_hed(s,f,it,iv);z=np.load(ROOT/f'p100_work/pressure_features_{s}_{f}.npz');assert np.array_equal(z['it'],it);F,Fq=z['F'],z['Fq']
    z=np.load(ROOT/f'p101_work/anchorcal_ref_{s}_{f}.npz');assert np.array_equal(z['it'],it);pr=z['p100']
    z=np.load(ROOT/f'p103_work/graph_features_{s}_{f}.npz');assert np.array_equal(z['it'],it);G,Gq=z['G'],z['Gq']
    ref=pd.read_csv(ROOT/f'deliverables/P103/oof_{s}.csv').set_index('idx').loc[iv];assert np.array_equal(ref.id,q.id)
    A,B=crossfit(tr,q);np.savez_compressed(ROOT/f'p104_work/net_features_{s}_{f}.npz',it=it,iv=iv,A=A,B=B)
    out=experts(tr,q,C,D,M,Mq,H,Hq,F,Fq,pr,ref.P100.to_numpy(),G,Gq,A,B)
    res=pd.DataFrame(dict(idx=iv,fold=f,y=q.discount.to_numpy(),P103=ref.INDUCTIVE.to_numpy(),P103T=ref.TRANSDUCTIVE.to_numpy(),**out));res.to_csv(ROOT/f'p104_work/net_{s}_{f}.csv',index=False)
    print(s,f,round(time.time()-t,1),'base',round(abs(res.y-res.P103).mean(),5),'best',sorted((float(abs(res.y-(.7*res.P103+.3*v)).mean()),k) for k,v in out.items())[:5],flush=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true');a=p.parse_args()
    jobs=[(s,f) for s in SEEDS for f in range(1,6)]
    jobs=[jobs[0],jobs[5]] if a.pilot else [j for j in jobs if not (ROOT/f'p104_work/net_{j[0]}_{j[1]}.csv').exists()]
    with ProcessPoolExecutor(max_workers=3) as ex:list(ex.map(run,jobs))
