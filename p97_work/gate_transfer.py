"""Conservative expert routing: learn weights on OOF reference surrogate only,
transfer same weight to actual P96 query anchor. No outer y is accepted for fit."""
from moe import *
from itertools import product
def actions(refpred,qp,tr,q,p96,proxy='strong'):
    def proxybase(r,d):
        m=d.km.isna().to_numpy()
        if proxy=='strong':
            return np.where(m,.40*r['surrogate']+.60*r['param_missing'],.30*r['surrogate']+.45*r['ordinal']+.25*r['param'])
        return np.where(m,.65*r['surrogate']+.35*r['param_missing'],.65*r['surrogate']+.35*r['ordinal'])
    b=proxybase(refpred,tr)
    A=[b];B=[p96];names=['P96']
    for k in ['ordinal','param','param_missing','domain_lad','geo_kernel','zero','atom']:
        for w in [.15,.25,.40]:
            A.append((1-w)*b+w*refpred[k]);B.append((1-w)*p96+w*qp[k]);names.append(f'{k}@{w:.2f}')
    return np.column_stack(A),np.column_stack(B),names
def learn_action(y,A,ix,pen=.005,z=1.0):
    # Conservative direct MAE gain vs inherited default, rather than best-expert labels.
    G=abs(y[ix,None]-A[ix,0,None])-abs(y[ix,None]-A[ix])
    score=G.mean(0)-z*G.std(0)/np.sqrt(len(ix));score[1:]-=pen
    k=int(np.argmax(score));return k,float(score[k]),float(G[:,k].mean())
def simple_groups(tr,q,A,B,y,group):
    if group=='type':
        a=groupcode(tr);b=groupcode(q)
    elif group=='type_km':
        a=tr.price_firm.to_numpy()*4+tr.seller_type.eq('dealer').to_numpy()*2+tr.km.isna().to_numpy()
        b=q.price_firm.to_numpy()*4+q.seller_type.eq('dealer').to_numpy()*2+q.km.isna().to_numpy()
    elif group=='private_flex':
        a=(tr.seller_type.eq('private')&tr.price_firm.eq(0)).to_numpy(int);b=(q.seller_type.eq('private')&q.price_firm.eq(0)).to_numpy(int)
    else:raise ValueError(group)
    return a,b
def eval_one(s,f):
    d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv]
    z=np.load(ROOT/f'p97_work/refpred_v2_calibrated_{s}_{f}.npz');assert np.array_equal(it,z['idx'])
    refpred={k:z[k] for k in z.files if k!='idx'}
    prior=pd.read_csv(ROOT/f'p97_work/moe_v2_calibrated_{s}_{f}.csv').set_index('idx').loc[iv]
    qp={k:prior['expert_'+k].to_numpy() for k in refpred};p96=prior.P96.to_numpy()
    Ft=gate_features(tr,C,M,refpred);Fq=gate_features(q,D,Mq,qp)
    arr={};routes={};y=tr.discount.to_numpy()
    for proxy in ['strong','base']:
        A,B,names=actions(refpred,qp,tr,q,p96,proxy)
        for group,zv,pen in product(['type','type_km','private_flex'],[.5,1.],[.005,.02]):
            a,b=simple_groups(tr,q,A,B,y,group);pr=p96.copy();rr={}
            for g in np.unique(b):
                ix=np.flatnonzero(a==g);j=np.flatnonzero(b==g)
                k=0
                if len(ix)>=160:k,sc,gg=learn_action(y,A,ix,pen,zv)
                pr[j]=B[j,k];rr[int(g)]=names[k]
            key=f'{proxy}_{group}_{zv}_{pen}';arr[key]=pr;routes[key]=rr
        for depth in [0,1,2,3]:
            for minleaf in [300,500]:
                key=f'{proxy}_tree{depth}_{minleaf}'
                t=train_tree(Ft,y,A,maxdepth=depth,minleaf=minleaf,penalty=.006,shrink=.12)
                pr,act=route(t,Fq,B);arr[key]=pr;routes[key]={'tree':t,'actions':{names[i]:int((act==i).sum()) for i in np.unique(act)}}
    out=pd.DataFrame(dict(idx=iv,fold=f,y=q.discount.to_numpy(),P96=p96,**arr))
    out.to_csv(ROOT/f'p97_work/transfer_{s}_{f}.csv',index=False)
    import json;(ROOT/f'p97_work/transfer_{s}_{f}.json').write_text(json.dumps(routes,indent=2))
if __name__=='__main__':
    import time
    jobs=[(s,f) for s in [84471613,84471614] for f in range(1,6)]
    while jobs:
        ready=[(s,f) for s,f in jobs if (ROOT/f'p97_work/moe_v2_calibrated_{s}_{f}.csv').exists()]
        for s,f in ready:
            eval_one(s,f);jobs.remove((s,f));print('transfer',s,f,flush=True)
        if jobs:time.sleep(4)
