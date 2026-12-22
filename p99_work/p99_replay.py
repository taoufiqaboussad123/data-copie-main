"""Selected P99 candidate experts. Only train references and test covariates."""
from structural import *
from selected import arrays_for_test
from calibrate_hedonic import compact
from residual import ordinal, smooth_lad,proxies
from risk import fit_critic
from selection import make_gate,sel_fit
from tobit import matrix,cdf
from geo_tobit import fit_bump
from geofield import fit_field
from hotspot import geom
from generative import inputs,density
from calibrate_transfer import weight_ord
import hashlib
def test_arrays():
    A,d,q,C,p,D,pv,M,Mq,N,Nq,G,Gq,T4,P97=arrays_for_test()
    Z=[np.load(ROOT/f'p99_work/test_hedonic_{k}.npz') for k in range(5)]
    for a,b in zip(A,Z):
        for k in ['it','iv','id']:assert np.array_equal(a[k],b[k])
    ii=np.concatenate([a['iv'] for a in A[:4]]);order=np.argsort(ii)
    H=np.concatenate([z['H'] for z in Z[:4]])[order];Hq=Z[4]['H']
    pp=pd.read_csv(ROOT/'deliverables/P98/P98_candidate_not_submitted.csv');assert pp.id.equals(q.id)
    z=np.load(ROOT/'p98_work/test_refpred.npz');assert np.array_equal(z['idx'],np.arange(len(d)));r={k:z[k] for k in z.files if k!='idx'}
    return d,q,C,p,D,pv,M,Mq,N,Nq,G,Gq,H,Hq,T4,pp.discount.to_numpy(),r
def prepare_experts(tr,q,C,p,D,pv,M,Mq,N,Nq,G,Gq,H,Hq,T4,P98,r,which):
    y=tr.discount.to_numpy();out={}
    # economical, re-train only selected expert(s)
    if any(c.startswith('hedcal::') for c in which):
        k=np.r_[np.arange(11),np.arange(11,N.shape[1],6),np.arange(12,N.shape[1],6),np.arange(13,N.shape[1],6)]
        E=compact(H,M);Eq=compact(Hq,Mq);X=np.c_[C,M,N[:,k],G,E];V=np.c_[D,Mq,Nq[:,k],Gq,Eq]
        for key in which:
            if not key.startswith('hedcal::'):continue
            name=key.split('::')[1]
            if name.startswith('resid_'):
                _,who,kind,w=name.split('_');out[key]=ordinal(X,y,proxies(r,tr,p)[who],V,P98,kind,float(w))
            elif name.startswith('lad_'):
                _,who,kind=name.split('_');out[key]=smooth_lad(X,y,proxies(r,tr,p)[who],V,P98,kind,.10,1.)
            else:
                raise ValueError(key)
    for key in which:
        if key.startswith('risk::'):
            name=key.split('::')[1];kind,style,model,proxy,w=name.split('_')
            pred=fit_critic(C,D,M,Mq,N,Nq,G,Gq,tr,q,p,P98,r,kind,style,model,proxy)
            out[key]=pred[float(w)]
    if any(c.startswith(('select::','geotobit::','geofield::','tobit::','gen::')) for c in which):
        X,V,A,B,AA,BB,sa,sb=matrix(tr,q,C,D,M,Mq,N,Nq,G,Gq,'rich')
        if any(c.startswith('select::') for c in which):
            eta,eq=make_gate(A,B,AA,BB,y,tr.seller_id)
            for key in which:
                if key.startswith('select::'):
                    name=key.split('::')[1];_,kind,mode,w=name.split('_')
                    out[key]=sel_fit(X,V,y,eta,eq,tr,q,kind,mode,float(w))[0]
        if any(c.startswith(('geotobit::','geofield::','tobit::')) for c in which):
            p0,_=gate(A,B,AA,BB,y,'log_0.12');z,_=gate(A,B,AA,BB,y,'hgb');p0=.65*p0+.35*z
            for key in which:
                if key.startswith('geotobit::'):
                    _,kind,K,w=key.split('::')[1].split('_');x,v=positive_design(A,B)
                    F=fit_bump(x,v,y,tr,q,geom(tr,q),kind,int(K),float(w))
                    out[key]=median(np.column_stack([p0,p0[:,None]+(1-p0[:,None])*F]))
                elif key.startswith('geofield::'):
                    kind,K,w=key.split('::')[1].split('_');x,v=positive_design(A,B)
                    F=fit_field(x,v,y,tr,q,geom(tr,q),kind,int(K),float(w))
                    out[key]=median(np.column_stack([p0,p0[:,None]+(1-p0[:,None])*F]))
                elif key.startswith('tobit::'):
                    _,kind,w=key.split('::')[1].split('_');F=cdf(X,V,A,B,y,kind,float(w))
                    out[key]=median(np.column_stack([p0,p0[:,None]+(1-p0[:,None])*F]))
        if any(c.startswith('gen::') for c in which):
            Z,Zq,K,L=inputs(tr,q,C,D,M,Mq,N,Nq,H,Hq);g=tr.price_firm.to_numpy(int)*2+tr.seller_type.eq('dealer').to_numpy(int);gq=q.price_firm.to_numpy(int)*2+q.seller_type.eq('dealer').to_numpy(int)
            train=[];test=[]
            for j in [1,2,3]:
                o=np.zeros((len(y),6))
                for i,b in GroupKFold(4).split(Z,groups=tr.seller_id):o[b]=density(Z[i],Z[b],K[i],K[b],g[i],g[b],y[i],j)
                train.append(np.clip(o,-20,0));test.append(np.clip(density(Z,Zq,K,L,g,gq,y,j),-20,0))
            S=np.column_stack(train);Sq=np.column_stack(test)
            F=tail_glm(A,B,AA,BB,y,'sqrt',.045);F2=tail_glm(A,B,AA,BB,y,'raw',.045)
            for key in which:
                if key.startswith('gen::'):
                    name,lam,tail=key.split('::')[1].split('_')
                    if name=='gmm':U=np.c_[S,Z,K];W=np.c_[Sq,Zq,L]
                    else:U=np.c_[S,A];W=np.c_[Sq,B]
                    zz,ll=gate(U,W,AA,BB,y,'log_'+lam);out[key]=combine(zz,ll,{'sqrt':F,'raw':F2,'pool':.5*(F+F2)}[tail])
    assert set(out)==set(which),(set(out),set(which));return out
def masks(q):
    firm=q.price_firm.eq(1).to_numpy();priv=q.seller_type.eq('private').to_numpy();miss=q.km.isna().to_numpy()
    return {'global':np.ones(len(q),bool),'except_private_flex_missing':~(~firm&priv&miss),'firm':firm,'dealer_flex':~firm&~priv,'private_flex_known':~firm&priv&~miss,'private_flex_missing':~firm&priv&miss}
def route(q,p,experts,rules):
    m=masks(q);out=p.copy();weight=np.zeros(len(p))
    for segment,key,w in rules:
        out+=np.where(m[segment],w*(experts[key]-p),0);weight+=w*m[segment]
    assert weight.max()<=1+1e-10
    return np.maximum(out,0)
def main():
    import json,argparse
    parser=argparse.ArgumentParser();parser.add_argument("--fresh",action="store_true");args=parser.parse_args()
    rules=json.loads((ROOT/'deliverables/P99/selection.json').read_text())['rules']
    which=sorted(set(x[1] for x in rules))
    tr,q,C,p,D,pv,M,Mq,N,Nq,G,Gq,H,Hq,T4,P98,r=test_arrays()
    cache=ROOT/'p99_work/test_experts.csv';ex={}
    if cache.exists() and not args.fresh:
        old=pd.read_csv(cache);assert old.id.equals(q.id) and np.allclose(old.P98,P98,atol=1e-10,rtol=0)
        for k in which:
            if k in old:ex[k]=old[k].to_numpy()
    missing=[k for k in which if k not in ex]
    if missing:ex.update(prepare_experts(tr,q,C,p,D,pv,M,Mq,N,Nq,G,Gq,H,Hq,T4,P98,r,missing))
    pd.DataFrame({'id':q.id,'P98':P98,**ex}).to_csv(ROOT/'p99_work/test_experts.csv',index=False)
    v=route(q,P98,ex,rules);assert np.isfinite(v).all() and np.all((v>=0)&(v<=100))
    sm=pd.read_csv(ROOT/'artifacts/data/sample_submission.csv');assert sm.id.equals(q.id)
    f=ROOT/'deliverables/P99/P99_candidate_not_submitted.csv';pd.DataFrame(dict(id=q.id,discount=v)).to_csv(f,index=False)
    print(dict(rows=len(v),changed=int((abs(v-P98)>1e-10).sum()),mean_abs_change=float(abs(v-P98).mean()),min=float(v.min()),max=float(v.max()),sha256=hashlib.sha256(f.read_bytes()).hexdigest()),flush=True)
if __name__=='__main__':main()
