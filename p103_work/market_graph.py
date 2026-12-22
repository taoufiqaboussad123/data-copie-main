"""P103 — graph of comparable cars using only official observable covariates.
No label is used in graph construction, no external data, no messages/id/seller
identity feature. Same seller excluded from comparator pool. Test covariates
included in optional transductive setting; compare inductive ref-only ablation.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for p in ['p99_work','p100_work','p101_work','p102_work']:sys.path.insert(0,str(ROOT/p))
from structural import *
from scipy.spatial.distance import cdist
from calibrate_hedonic import get_hed,compact
from residual import smooth_lad
from anchorcal import offset_fit

def pack(d):
    p=normalize(d);age=2019-d.reg_year.to_numpy(float);km=d.km.to_numpy(float)
    eng=np.where(d.engine_l>10,d.engine_l/1000,d.engine_l)
    opt=d.filter(regex='^opt_').to_numpy(float);nopt=opt.sum(1)
    raw=np.c_[age,eng,np.log1p(np.maximum(km,0)),np.log1p(np.maximum(km,0)/np.maximum(age,1)),p,nopt,d.first_owner,d.service_history.eq('oui'),d.n_photos,np.log1p(d.desc_length),d.price_firm,d.seller_type.eq('dealer')]
    cat=d[['make','model','gearbox','fuel','body_type','origin','city','version']].fillna('NA').astype(str).to_numpy()
    return raw,cat,opt,d[['lat','lon']].to_numpy(),d.seller_id.to_numpy()
def quant(v,w,qq):
    # weighted quantile with finite masks, fallback explicitly handled
    ii=np.argsort(v,axis=1);v=np.take_along_axis(v,ii,axis=1);w=np.take_along_axis(w,ii,axis=1)
    cum=np.cumsum(w,axis=1);n=cum[:,-1];j=np.argmax(cum>=n[:,None]*qq,axis=1)
    ans=v[np.arange(len(v)),j];return np.where(n>1e-9,ans,np.nan)
def graph(ref,q):
    # The query's labels are not read by any feature calculation.
    A,C,O,G,S=pack(ref);B,D,P,H,T=pack(q)
    ans=[];nr=len(A);K=min(110,nr)
    for lo in range(0,len(q),200):
        sl=slice(lo,min(lo+200,len(q)));u=B[sl];v=D[sl];n=len(u)
        # Partial pooling from exact model to same make/technical class.
        eq=[v[:,j,None]==C[None,:,j] for j in range(C.shape[1])]
        age=u[:,0,None]-A[None,:,0];eng=u[:,1,None]-A[None,:,1]
        static=(age/4.5)**2+np.minimum((eng/.7)**2,4)+3.3*(~eq[0])+2.6*(~eq[1])+.8*(~eq[2])+.7*(~eq[3])+1.0*(~eq[4])+.35*(~eq[5])+.25*(~eq[7])
        kmd=u[:,2,None]-A[None,:,2]
        known=np.isfinite(kmd)
        cond=static+np.where(known,np.minimum((kmd/.95)**2,5),.6*(np.isfinite(u[:,2,None])!=np.isfinite(A[None,:,2])))+.18*np.minimum(abs(u[:,5,None]-A[None,:,5]),8)
        dis=cdist(H[sl],G,'sqeuclidean')
        local=cond+3.5*(~eq[6])+np.where(eq[6],np.minimum(dis/.0008,4),0)
        # Price-conditioned posterior of unrecorded odometer (comparison with
        # vehicles of same specification/value without assuming missing km).
        pdelta=u[:,4,None]-A[None,:,4]
        mnar=static+np.minimum((pdelta/.35)**2,8)+.5*(~np.isfinite(A[None,:,2]))
        # model/year neighbors without hard price or mileage condition.
        same=T[sl,None]==S[None,:]
        rr=[]
        for label,dist in [('static',static),('condition',cond),('local',local),('km_posterior',mnar)]:
            dist=np.where(same,np.inf,dist)
            ii=np.argpartition(dist,K-1,axis=1)[:,:K];dd=np.take_along_axis(dist,ii,axis=1)
            finite=np.isfinite(dd)
            mn=np.min(dd,axis=1);mn=np.where(np.isfinite(mn),mn,0)
            # fixed metric scale, retain support information; adaptive bandwidth
            # gives comparability when uncommon models need partial pooling.
            W=np.where(finite,np.exp(-np.maximum(dd-mn[:,None],0)/1.1),0.)
            w=W/np.maximum(W.sum(1,keepdims=True),1e-12)
            Z=A[ii];p=Z[:,:,4];kp=np.isfinite(Z[:,:,2]);km=np.where(kp,Z[:,:,2],0)
            mu=(w*p).sum(1);md=quant(p,w,.5);q10=quant(p,w,.15);q90=quant(p,w,.85);wid=np.maximum(q90-q10,.10)
            rank=(w*(p<u[:,4,None])).sum(1)+.5*(w*(p==u[:,4,None])).sum(1)
            # local regression adjusted for depreciation and technical differences.
            age_=Z[:,:,0]-u[:,0,None];eng_=Z[:,:,1]-u[:,1,None]
            kd=km-u[:,None,2];kd=np.where(kp&np.isfinite(kd),kd,0)
            X=np.stack([np.ones_like(age_),age_/4.5,eng_/.7,kd/.95,(v[:,1,None]==C[ii,1]).astype(float)-1],axis=2)
            if label in ['static','km_posterior']:X[:,:,3]=0
            gram=np.einsum('nki,nk,nkj->nij',X,w,X)+np.diag([1e-5,.2,.2,.18,.35])[None,:,:]
            rhs=np.einsum('nki,nk,nk->ni',X,w,p)
            beta=np.linalg.solve(gram,rhs[:,:,None])[:,:,0]
            diff=u[:,4]-beta[:,0]
            # mileage posterior: quantiles in log mileage and annual mileage
            wk=w*kp;mean_k=(wk*km).sum(1)/np.maximum(wk.sum(1),1e-8)
            qkm=quant(km,wk,.5);kmwid=quant(km,wk,.85)-quant(km,wk,.15)
            ann=np.nan_to_num(Z[:,:,3]);mean_ann=(wk*ann).sum(1)/np.maximum(wk.sum(1),1e-8)
            # effective sample, density and within-market behavior context
            neff=1/np.maximum((w*w).sum(1),1e-9)
            same_model=(v[:,1,None]==C[ii,1]);match=(w*same_model).sum(1)
            feats=np.c_[u[:,4]-mu,u[:,4]-md,(u[:,4]-md)/wid,wid,rank,diff,neff,mn,match,
                        np.sum(w*kp,axis=1),mean_k,qkm,kmwid,u[:,2]-qkm,mean_ann,u[:,3]-mean_ann,
                        u[:,5:]-(w[:,:,None]*Z[:,:,5:]).sum(1),
                        (w*(p<u[:,4,None]-.1)).sum(1),(w*(p>u[:,4,None]+.1)).sum(1)]
            rr.append(feats)
        out=np.column_stack(rr)
        # explicit local-vs-national pressure, condition vs specification
        L=rr[0].shape[1]
        out=np.c_[out,rr[2][:,:6]-rr[1][:,:6],rr[1][:,:6]-rr[0][:,:6],rr[3][:,10:15]-rr[0][:,10:15]]
        ans.append(out)
    return np.concatenate(ans,axis=0)
def all_graph():
    # transductive covariate-only graph, no labels, no use of id as a feature
    tr=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c not in ['n_messages','discount','id'])
    q=pd.read_csv(ROOT/'artifacts/data/test.csv',usecols=lambda c:c not in ['n_messages','discount','id'])
    all=pd.concat([tr,q],ignore_index=True)
    G=graph(all,all);np.savez_compressed(ROOT/'p103_work/market_all_graph.npz',train=G[:len(tr)],test=G[len(tr):])
    print('all graph',G.shape,flush=True)
def run(job):
    s,f=job;t=time.time();d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv]
    H,Hq=get_hed(s,f,it,iv);E,Eq=compact(H,M),compact(Hq,Mq)
    z=np.load(ROOT/f'p100_work/pressure_features_{s}_{f}.npz');assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv);F,Fq=z['F'],z['Fq']
    z=np.load(ROOT/f'p101_work/anchorcal_ref_{s}_{f}.npz');assert np.array_equal(z['it'],it);pr=z['p100']
    ref=pd.read_csv(ROOT/f'deliverables/P100/oof_{s}.csv').set_index('idx').loc[iv];assert np.array_equal(ref.id,q.id)
    # training rows' comparator pools exclude own seller, and hence self;
    # all training comparators may share no target information.
    G=graph(tr,tr);Gq=graph(tr,q)
    z=np.load(ROOT/'p103_work/market_all_graph.npz');A,B=z['train'][it],z['train'][iv]
    np.savez_compressed(ROOT/f'p103_work/graph_features_{s}_{f}.npz',it=it,iv=iv,G=G,Gq=Gq,A=A,B=B)
    X=np.c_[C[:,:37],M,E,F];V=np.c_[D[:,:37],Mq,Eq,Fq]
    y=tr.discount.to_numpy();pq=ref.P100.to_numpy();out={}
    for key,a,b in [('inductive',G,Gq),('transductive',A,B)]:
        for kind in ['relative','tail']:
            out[key+'_lad_'+kind]=smooth_lad(np.c_[X,a],y,pr,np.c_[V,b],pq,kind,.10,1.)
        out[key+'_cdf']=offset_fit(np.c_[X,a],np.c_[V,b],C,D,y,pr,pq,'atom',.06,True)
    res=pd.DataFrame(dict(idx=iv,fold=f,y=q.discount.to_numpy(),P100=pq,**out));res.to_csv(ROOT/f'p103_work/graph_{s}_{f}.csv',index=False)
    print(s,f,round(time.time()-t,1),sorted((abs(res.y-(.8*res.P100+.2*z)).mean(),k) for k,z in out.items()),flush=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true');a=p.parse_args()
    if not (ROOT/'p103_work/market_all_graph.npz').exists():all_graph()
    jobs=[(s,f) for s in SEEDS for f in range(1,6)]
    if a.pilot:jobs=jobs[:2]
    else:jobs=[j for j in jobs if not (ROOT/f'p103_work/graph_{j[0]}_{j[1]}.csv').exists()]
    with ProcessPoolExecutor(max_workers=3) as ex:list(ex.map(run,jobs))
