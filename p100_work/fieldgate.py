"""Inner seller-group-disjoint risk routing between P99 field and P100 modulated
field. Historical crossfit feature arrays are inherited, so internal feature
dependencies are not fully nested; outer query y is never used.
"""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'p99_work'))
from structural import *
from geofield import fit_field
from modulated import fit_field2,CONFIGS
from tobit import matrix
from hotspot import geom
from calibrate_hedonic import get_hed,compact

def predict_fields(tr,q,C,D,M,Mq,N,Nq,G,Gq,H,Hq):
    y=tr.discount.to_numpy();_,_,A,B,AA,BB,*_=matrix(tr,q,C,D,M,Mq,N,Nq,G,Gq,'rich');X,V=positive_design(A,B)
    p0,_=gate(A,B,AA,BB,y,'log_0.12');z,_=gate(A,B,AA,BB,y,'hgb');p0=.65*p0+.35*z
    coords=geom(tr,q)
    F=fit_field(X,V,y,tr,q,coords,'raw',3,.02)
    S=median(np.column_stack([p0,p0[:,None]+(1-p0[:,None])*F]))
    F,_=fit_field2(X,V,y,tr,q,coords,compact(H,M),compact(Hq,Mq),CONFIGS['field_four'])
    T=median(np.column_stack([p0,p0[:,None]+(1-p0[:,None])*F]))
    return S,T
def gate_design(tr,q,C,D,M,Mq,H,Hq,S,T,Sq,Tq):
    a,b,ca,cb=raw_design(tr,q);g,h,ga,gb,xy,xq=geo_basis(tr,q)
    # few interpretable regimes only, not sparse identifiers or categories
    jj=[0,1,2,4,6,7,8,9,12,16,17]
    E,Eq=compact(H,M),compact(Hq,Mq)
    A=np.c_[a[:,jj],ga,C[:,:12],M[:,:6],E[:,[0,2,3,5]],S,T,T-S,abs(T-S)]
    B=np.c_[b[:,jj],gb,D[:,:12],Mq[:,:6],Eq[:,[0,2,3,5]],Sq,Tq,Tq-Sq,abs(Tq-Sq)]
    im=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True);A=im.fit_transform(A);B=im.transform(B)
    sc=StandardScaler().fit(A);return np.clip(sc.transform(A),-4,4),np.clip(sc.transform(B),-4,4)
def fit_weights(tr,q,C,D,M,Mq,H,Hq,S,T,Sq,Tq):
    A,B=gate_design(tr,q,C,D,M,Mq,H,Hq,S,T,Sq,Tq)
    # Target is empirical conditional gain normalized by movement. Fit only
    # private negotiable known-km reference. Weight shrinkage prevents routing
    # hard on noisy "winner" labels.
    y=tr.discount.to_numpy();i=(tr.seller_type.eq('private')&tr.price_firm.eq(0)&tr.km.notna()).to_numpy()
    dist=T-S;target=(abs(y-S)-abs(y-T))/np.maximum(abs(dist),.05)
    # weight by movement but cap influence of rare very large disagreements
    wt=np.minimum(abs(dist),4)+.1
    out={}
    for name in ['ridge','tree']:
        if name=='ridge':m=Ridge(alpha=130).fit(A[i],target[i],sample_weight=wt[i])
        else:m=HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=7,min_samples_leaf=90,l2_regularization=20,learning_rate=.04,random_state=100).fit(A[i],target[i],sample_weight=wt[i])
        v=m.predict(B)
        for scale in [1.,2.]:
            out[name+'_'+str(scale)]=np.clip(.5+scale*v,.05,.95)
    return out
def inner(tr,C,M,N,G,H):
    y=tr.discount.to_numpy();S=np.zeros(len(y));T=np.zeros(len(y))
    for a,b in GroupKFold(4).split(tr,groups=tr.seller_id):
        S[b],T[b]=predict_fields(tr.iloc[a],tr.iloc[b],C[a],C[b],M[a],M[b],N[a],N[b],G[a],G[b],H[a],H[b])
    return S,T
def experts(tr,q,C,D,M,Mq,N,Nq,G,Gq,H,Hq,P99,Sq,Tq,ref=None):
    S,T=inner(tr,C,M,N,G,H) if ref is None else ref
    w=fit_weights(tr,q,C,D,M,Mq,H,Hq,S,T,Sq,Tq)
    # P99 currently contains 40% S on private flexible known. Replace part
    # of exactly that component; other P99 components are unchanged.
    i=(q.seller_type.eq('private')&q.price_firm.eq(0)&q.km.notna()).to_numpy()
    return {k:np.maximum(0,P99+.4*i*v*(Tq-Sq)) for k,v in w.items()},w
def run(job):
    import time
    s,f=job;t=time.time();d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv]
    N,Nq,_,_=get_transfer(s,f,it,iv);G,Gq=get_geo(s,f,it,iv);H,Hq=get_hed(s,f,it,iv)
    ref=pd.read_csv(ROOT/f'deliverables/P99/oof_{s}.csv').set_index('idx').loc[iv];assert np.array_equal(q.id,ref.id)
    # Outer fields must already have been computed.
    import time
    path=ROOT/f'p100_work/modulated_{s}_{f}.csv'
    while not path.exists():time.sleep(1)
    v=pd.read_csv(path).set_index('idx').loc[iv]
    Sq=ref['geofield::raw_3_0.02'].to_numpy();Tq=v.field_four.to_numpy()
    S,T=inner(tr,C,M,N,G,H);np.savez_compressed(ROOT/f'p100_work/fieldgate_ref_{s}_{f}.npz',it=it,S=S,T=T)
    out,w=experts(tr,q,C,D,M,Mq,N,Nq,G,Gq,H,Hq,ref.P99.to_numpy(),Sq,Tq,(S,T))
    out.update({'fixed_'+str(a):np.maximum(0,ref.P99.to_numpy()+.4*a*(q.seller_type.eq('private')&q.price_firm.eq(0)&q.km.notna()).to_numpy()*(Tq-Sq)) for a in [.25,.5,.75,1.]})
    a=pd.DataFrame(dict(idx=iv,fold=f,y=q.discount.to_numpy(),P99=ref.P99.to_numpy(),**out))
    a.to_csv(ROOT/f'p100_work/fieldgate_{s}_{f}.csv',index=False)
    print(s,f,round(time.time()-t,1),sorted((abs(a.y-v).mean(),k) for k,v in out.items()),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=5) as ex:list(ex.map(run,[(s,f) for s in SEEDS for f in range(1,6)]))
