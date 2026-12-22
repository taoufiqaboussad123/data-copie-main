"""Pilote FM de rang 2, sans accès au test ni soumission."""
import os,sys,time,json,hashlib,subprocess
from pathlib import Path
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
if __name__=='__main__' and '--supervise' in sys.argv:
    try:
        p=subprocess.run([sys.executable,'-B','-X','utf8',str(Path(__file__).resolve()),'--run'],
                         timeout=560)
        sys.exit(p.returncode)
    except subprocess.TimeoutExpired:
        (OUT/'status.json').write_text(json.dumps({'status':'timeout','seconds_limit':560}),encoding='utf8')
        sys.exit(2)
sys.path.insert(0,str(ROOT))
from research.campagne_p63_a.cpu_limit import limit_to_half
CPU=limit_to_half()
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.model_selection import KFold

SHA='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
EPOCHS=(10,25,50,100,200,300)
LAMBDA=.01
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(name,obj): (OUT/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf8')

def price(d):
    p=pd.to_numeric(d.price_mad,errors='coerce').to_numpy(float)
    p=np.where(p<1000,p*1000,p)
    return np.log(np.where(p>0,p,np.nan))

def keys(d,fields):
    cols=[]
    for f in fields:
        if f=='band': cols.append((d.reg_year//4*4).astype('Int64').astype(str).to_numpy())
        else: cols.append(d[f].fillna('__missing__').astype(str).to_numpy())
    return list(zip(*cols))

def reference(tr,query):
    p=price(tr); med=float(np.nanmedian(p)); p=np.where(np.isfinite(p),p,med)
    qp=price(query); qp=np.where(np.isfinite(qp),qp,med)
    trainref=(p.sum()-p)/max(1,len(p)-1)
    queryref=np.full(len(query),p.mean())
    for fields,alpha in [(('make',),30),(('make','model'),20),(('make','model','band'),10)]:
        tk=keys(tr,fields); qk=keys(query,fields); table={}
        for k,v in zip(tk,p):
            s,n=table.get(k,(0.,0)); table[k]=(s+v,n+1)
        ts=np.array([table[k][0] for k in tk])-p
        tn=np.array([table[k][1] for k in tk])-1
        qs=np.array([table.get(k,(0.,0))[0] for k in qk])
        qn=np.array([table.get(k,(0.,0))[1] for k in qk])
        trainref=(ts+alpha*trainref)/(tn+alpha)
        queryref=(qs+alpha*queryref)/(qn+alpha)
    return p,p-trainref,qp,qp-queryref

def features(tr,query):
    assert 'n_messages' not in tr and 'n_messages' not in query
    p,g,qp,qg=reference(tr,query)
    opts=sorted(c for c in tr if c.startswith('opt_'))
    def cat(d):
        out=pd.DataFrame(index=range(len(d)))
        for c in ('make','model','version','city','seller_type'):
            out[c]=d[c].fillna('__missing__').astype(str).to_numpy()
        out['band']=(d.reg_year//4*4).astype('Int64').astype(str).to_numpy()
        out['km_missing']=d.km.isna().astype(str).to_numpy()
        return out
    a,b=cat(tr),cat(query); cols={}; width=0
    for c in a:
        vc=a[c].value_counts()
        known=sorted(set(vc[vc>=10].index)|{'__missing__','__rare__'})
        cols[c]={v:width+j for j,v in enumerate(known)}; width+=len(known)
    def encode(frame):
        rr=[]; cc=[]
        for c,lookup in cols.items():
            ix=[lookup.get(v,lookup['__rare__']) for v in frame[c]]
            rr.extend(range(len(frame))); cc.extend(ix)
        return sparse.csr_matrix((np.ones(len(rr)),(rr,cc)),shape=(len(frame),width))
    def num(d,p,g):
        km=pd.to_numeric(d.km,errors='coerce').to_numpy(float)
        km=np.where(km>=0,np.log1p(np.maximum(km,0)),np.nan)
        return np.column_stack([p,g,pd.to_numeric(d.reg_year,errors='coerce'),km])
    na=num(tr,p,g); nb=num(query,qp,qg)
    med=np.nanmedian(na,axis=0); med=np.nan_to_num(med)
    na=np.where(np.isfinite(na),na,med); nb=np.where(np.isfinite(nb),nb,med)
    mu=na.mean(axis=0); sd=na.std(axis=0); sd=np.where(sd>1e-9,sd,1.)
    na=np.clip((na-mu)/sd,-5,5); nb=np.clip((nb-mu)/sd,-5,5)
    def binary(d):
        return np.column_stack([d.price_firm.to_numpy(float),d[opts].fillna(0).to_numpy(float)])
    return (sparse.hstack([encode(a),sparse.csr_matrix(na),sparse.csr_matrix(binary(tr))],format='csr'),
            sparse.hstack([encode(b),sparse.csr_matrix(nb),sparse.csr_matrix(binary(query))],format='csr'))

def unpack(theta,d,k):
    return theta[0],theta[1:1+d],theta[1+d:].reshape(d,k)
def value_grad(theta,X,X2,y,k,gradient=True):
    n,d=X.shape; bias,w,V=unpack(theta,d,k)
    pred=bias+X@w
    if k:
        z=X@V
        pred=pred+.5*np.sum(z*z-X2@(V*V),axis=1)
    err=pred-y
    loss=float(np.mean(abs(err))+LAMBDA*(w@w+np.sum(V*V)))
    if not gradient: return loss,pred
    e=np.sign(err)/n
    gw=np.asarray(X.T@e).ravel()+2*LAMBDA*w
    if k:
        gv=X.T@(e[:,None]*z)-(X2.T@e)[:,None]*V+2*LAMBDA*V
        grad=np.r_[e.sum(),gw,np.asarray(gv).ravel()]
    else: grad=np.r_[e.sum(),gw]
    return loss,pred,grad

def initial(d,k,y,seed):
    rng=np.random.default_rng(seed)
    return np.r_[np.median(y)+.0137,np.zeros(d),rng.normal(0,.05,(d,k)).ravel()]
def gradient_check(X,y):
    X2=X.multiply(X).tocsr(); k=2
    theta=initial(X.shape[1],k,y,810022)
    _,_,g=value_grad(theta,X,X2,y,k)
    rng=np.random.default_rng(123)
    nonzero=np.flatnonzero(abs(g)>1e-4)
    ix=rng.choice(nonzero,size=min(15,len(nonzero)),replace=False)
    worst=0.
    for i in ix:
        a=theta.copy(); c=theta.copy(); a[i]+=1e-6; c[i]-=1e-6
        fa=value_grad(a,X,X2,y,k,False)[0]; fc=value_grad(c,X,X2,y,k,False)[0]
        worst=max(worst,abs((fa-fc)/2e-6-g[i]))
    if worst>1e-5: raise RuntimeError(f'Gradient incorrect {worst}')
    return float(worst)

def fit(X,y,Q,yq,k,seed,epochs,checkpoints=()):
    X2=X.multiply(X).tocsr(); Q2=Q.multiply(Q).tocsr()
    theta=initial(X.shape[1],k,y,seed); m=np.zeros_like(theta); v=np.zeros_like(theta)
    trace={}
    for ep in range(1,epochs+1):
        loss,_,g=value_grad(theta,X,X2,y,k)
        m=.9*m+.1*g; v=.999*v+.001*g*g
        theta-=.02*(m/(1-.9**ep))/(np.sqrt(v/(1-.999**ep))+1e-8)
        if ep in checkpoints:
            _,pt=value_grad(theta,Q,Q2,yq,k,False)
            trace[str(ep)]=float(np.mean(abs(yq-np.clip(pt,0,10))))
    _,pred=value_grad(theta,Q,Q2,np.zeros(Q.shape[0]),k,False)
    return np.clip(pred,0,10)*10,trace

def main():
    start=time.perf_counter()
    if (OUT/'results.json').exists(): raise FileExistsError('Résultats existants')
    path=ROOT/'data/train.csv'; assert sha(path)==SHA
    d=pd.read_csv(path,usecols=lambda c:c!='n_messages')
    assert len(d)==5000 and d.id.is_unique and 'n_messages' not in d
    it,iv=next(KFold(5,shuffle=True,random_state=220319).split(d))
    tr=d.iloc[it].reset_index(drop=True); q=d.iloc[iv].reset_index(drop=True)
    with np.load(ROOT/'research/campagne_p83_ter/fold_1.npz',allow_pickle=False) as z:
        assert np.array_equal(z['idx'],iv) and np.array_equal(z['id'],q.id.to_numpy(dtype=str))
        s11=z['T0'].copy(); s12=z['T4'].copy()
    y=tr.discount.to_numpy(float)/10
    curves={str(k):[] for k in (0,2)}; grad=None
    for j,(ia,ib) in enumerate(KFold(3,shuffle=True,random_state=810021).split(tr)):
        assert not np.intersect1d(ia,ib).size
        a,b=tr.iloc[ia].reset_index(drop=True),tr.iloc[ib].reset_index(drop=True)
        X,Q=features(a,b); ya=a.discount.to_numpy(float)/10; yb=b.discount.to_numpy(float)/10
        if grad is None: grad=gradient_check(X,ya)
        for k in (0,2):
            _,trace=fit(X,ya,Q,yb,k,810022,300,EPOCHS)
            curves[str(k)].append(trace)
        print('Sous-pli',j+1,round(time.perf_counter()-start,1),'s',flush=True)
    chosen={str(k):min(EPOCHS,key=lambda ep:np.mean([v[str(ep)] for v in curves[str(k)]]))
            for k in (0,2)}
    X,Q=features(tr,q); dummy=np.zeros(len(q))
    t2,_=fit(X,y,Q,dummy,0,810022,chosen['0'])
    t3,_=fit(X,y,Q,dummy,2,810022,chosen['2'])
    alt,_=fit(X,y,Q,dummy,2,810023,chosen['2'])
    t4=.75*s12+.25*t3
    preds=dict(T0=s11,T1=s12,T2=t2,T3=t3,T4=t4,T3_init2=alt)
    assert all(np.isfinite(v).all() for v in preds.values())
    np.savez_compressed(OUT/'pilot.npz',idx=iv,id=q.id.to_numpy(dtype=str),**preds)
    target=q.discount.to_numpy(float)
    loss={k:abs(target-v) for k,v in preds.items()}
    firm=q.price_firm.eq(1).to_numpy()
    def unseen(fields):
        known=set(keys(tr,fields))
        return np.array([k not in known for k in keys(q,fields)])
    model_counts=tr.model.value_counts()
    rare=q.model.map(model_counts).fillna(0).to_numpy()<10
    masks=dict(tous=np.ones(len(q),bool),negociables=~firm,fermes=firm,
        anciens_negociables_sans_km=~firm & q.reg_year.le(2011).to_numpy() & q.km.isna().to_numpy(),
        modele_rare_ou_inconnu=rare,version_absente=q.version.isna().to_numpy(),
        modele_inconnu=unseen(('make','model')),interaction_modele_version_inconnue=unseen(('model','version')),
        interaction_modele_ville_inconnue=unseen(('model','city')))
    segments={k:dict(n=int(m.sum()),mae={p:float(v[m].mean()) for p,v in loss.items()})
              for k,m in masks.items() if m.any()}
    codes,labels=pd.factorize(q.seller_id.astype(str)); ng=len(labels)
    pairs=[('T0','T2'),('T0','T3'),('T1','T3'),('T1','T4'),('T2','T3')]
    sums=np.stack([np.bincount(codes,weights=loss[a]-loss[b],minlength=ng) for a,b in pairs])
    count=np.bincount(codes,minlength=ng); rng=np.random.default_rng(810024); draws=[]
    for _ in range(100):
        ix=rng.integers(0,ng,size=(50,ng))
        draws.append((sums[:,ix].sum(axis=2)/count[ix].sum(axis=1)).T)
    draws=np.concatenate(draws); alpha=.05/(2*len(pairs))
    comparisons={a+'_'+b:dict(gain=float((loss[a]-loss[b]).mean()),
        ci95_bonferroni=np.quantile(draws[:,j],[alpha,1-alpha]).tolist())
        for j,(a,b) in enumerate(pairs)}
    complement={}
    for a,b in [('T3','T0'),('T3','T1'),('T3','T3_init2')]:
        ra=target-preds[a]; rb=target-preds[b]
        complement[a+'_'+b]=dict(residual_correlation=float(np.corrcoef(ra,rb)[0,1]),
            opposite_sign_fraction=float((ra*rb<0).mean()),
            mean_abs_prediction_difference=float(abs(preds[a]-preds[b]).mean()))
    result=dict(status='complete',fold=1,seed=220319,cpu_affinity_limit=CPU,
        selected_epochs=chosen,inner_mae_scaled=curves,gradient_max_error=grad,
        mae={k:float(v.mean()) for k,v in loss.items()},segments=segments,
        comparisons=comparisons,complementarity=complement,
        initialization=dict(main_seed=810022,alternate_seed=810023,
            mae_delta=float((loss['T3_init2']-loss['T3']).mean()),
            mean_abs_prediction_difference=float(abs(t3-alt).mean())),
        seconds=time.perf_counter()-start,train_sha256=sha(path),script_sha256=sha(Path(__file__)),
        protocol_sha256=sha(OUT/'PROTOCOLE.md'))
    dump('results.json',result); dump('status.json',dict(status='complete'))
    print(json.dumps(dict(mae=result['mae'],epochs=chosen,seconds=result['seconds']),indent=2),flush=True)

if __name__=='__main__':
    try: main()
    except Exception as e:
        dump('status.json',dict(status='failed',error=str(e)))
        raise
