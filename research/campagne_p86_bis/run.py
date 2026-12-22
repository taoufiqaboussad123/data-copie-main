"""Pilote P86-bis, apprentissages imbriqués et sortie sans modification des références."""
import os,sys,subprocess,time,json,hashlib
from pathlib import Path
OUT=Path(__file__).resolve().parent; ROOT=OUT.parents[1]
if __name__=='__main__' and '--supervise' in sys.argv:
    try:
        r=subprocess.run([sys.executable,'-B','-X','utf8',str(Path(__file__).resolve())],timeout=780)
        sys.exit(r.returncode)
    except subprocess.TimeoutExpired:
        (OUT/'status.json').write_text(json.dumps({'status':'timeout','seconds':780}),encoding='utf8'); sys.exit(2)
sys.path.insert(0,str(ROOT))
from research.campagne_p63_a.cpu_limit import limit_to_half
CPU=limit_to_half()
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit,log_expit
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

SHA='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
LOW=.035  # 0,35 point / 10
def dump(name,obj): (OUT/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
def logcdf(z):
    return np.where(z<=0,-np.log(2)+z,np.log1p(-.5*np.exp(-np.maximum(z,0))))
def logdiff(a,b): return a+np.log(-np.expm1(np.minimum(b-a,-1e-15)))
def logprob(mu,lb,l,h):
    b=np.exp(lb); zl=(l-mu)/b; zh=(h-mu)/b; za=(LOW-mu)/b
    # Survie à droite du mode pour éviter la soustraction de CDF proches de 1.
    lp=np.where(zl>=0,logdiff(logcdf(-zl),logcdf(-zh)),logdiff(logcdf(zh),logcdf(zl)))
    ls=logcdf(-za)
    fl=np.exp(-np.log(2)-lb-abs(zl)-lp); fh=np.exp(-np.log(2)-lb-abs(zh)-lp)
    fa=np.exp(-np.log(2)-lb-abs(za)-ls)
    return lp-ls,fl-fh-fa,(l-mu)*fl-(h-mu)*fh-(LOW-mu)*fa

class Design:
    cats=['make','model','version','city','seller_type','fuel','gearbox','body_type','service_history','seller_id']
    def raw(self,d,ref=None):
        p=d.price_mad.to_numpy(float); p=np.log(np.where(p<1000,p*1000,p))
        if ref is None: ref=d
        rp=ref.price_mad.to_numpy(float); rp=np.log(np.where(rp<1000,rp*1000,rp))
        same=d is ref
        keys=lambda f,level: list(zip(*[f[c].fillna('__NA__').astype(str).to_numpy() for c in ['make','model'][:level]],
                 *([((f.reg_year//4)*4).astype('Int64').astype(str).to_numpy()] if level==3 else []))) if level else [()] * len(f)
        base=(rp.sum()-rp)/(len(rp)-1) if same else np.full(len(d),rp.mean())
        for level,alpha in [(1,30),(2,20),(3,10)]:
            tab={}
            for k,v in zip(keys(ref,level),rp):
                a,n=tab.get(k,(0.,0)); tab[k]=(a+v,n+1)
            vals=[tab.get(k,(0.,0)) for k in keys(d,level)]
            sums=np.array([v[0] for v in vals]); counts=np.array([v[1] for v in vals])
            if same: sums=sums-rp; counts=counts-1
            base=(sums+alpha*base)/(counts+alpha)
        year=d.reg_year.to_numpy(float); km=d.km.to_numpy(float)
        num=np.column_stack([2026-year,p,p-base,np.log1p(np.maximum(km,0)),d.n_photos,
             d.engine_l.where(d.engine_l<=10,d.engine_l/1000),d.fiscal_power,
             np.log1p(d.seller_n_ads.clip(lower=0)),np.log1p(d.seller_since_months.clip(lower=0)),
             d.desc_length,d.title_length,np.isnan(km),d.price_firm,d.phone_verified,d.first_owner])
        opts=sorted(c for c in d if c.startswith('opt_'))
        return num,d[self.cats].fillna('__NA__').astype(str),d[opts].fillna(0).to_numpy(float)
    def fit(self,d):
        a,c,o=self.raw(d,d)
        self.med=np.nan_to_num(np.nanmedian(a,axis=0)); a=np.where(np.isfinite(a),a,self.med)
        self.mean=a.mean(axis=0); self.sd=np.where(a.std(axis=0)>1e-8,a.std(axis=0),1.)
        self.enc=OneHotEncoder(min_frequency=15,handle_unknown='infrequent_if_exist',sparse_output=True).fit(c)
        self.ref=d; return self.transform_parts(a,c,o)
    def transform_parts(self,a,c,o):
        a=np.where(np.isfinite(a),a,self.med); a=np.clip((a-self.mean)/self.sd,-5,5)
        X=sparse.hstack([np.ones((len(a),1)),sparse.csr_matrix(a),self.enc.transform(c),sparse.csr_matrix(o)],format='csr')
        dealer=c.seller_type.eq('dealer').to_numpy(float)
        G=np.column_stack([np.ones(len(a)),a[:,0],a[:,1],a[:,2],a[:,4],a[:,11],dealer])
        return X,G
    def query(self,d): return self.transform_parts(*self.raw(d,self.ref))

def objective(t,X,G,y,k):
    n,d=X.shape; l=y-.005; h=y+.005
    if k==1:
        beta=t[:d]; lb=t[d]; mu=X@beta
        lp,dm,ds=logprob(mu,lb,l,h)
        pen=.015*(beta[1:]@beta[1:])+.005*lb**2
        gb=-np.asarray(X.T@dm).ravel()/n; gb[1:]+=.03*beta[1:]
        return float(-lp.mean()+pen),np.r_[gb,-ds.mean()+.01*lb]
    b1=t[:d]; b2=t[d:2*d]; lb1,lb2=t[2*d:2*d+2]; gamma=t[2*d+2:]
    m1=X@b1; m2=X@b2; gate=G@gamma
    lp1,dm1,ds1=logprob(m1,lb1,l,h); lp2,dm2,ds2=logprob(m2,lb2,l,h)
    a=log_expit(gate)+lp1; b=log_expit(-gate)+lp2; lp=np.logaddexp(a,b)
    r=np.exp(a-lp); r2=1-r
    pen=.0075*(b1[1:]@b1[1:]+b2[1:]@b2[1:])+.025*(gamma[1:]@gamma[1:])+.005*(lb1**2+lb2**2)
    g1=-np.asarray(X.T@(r*dm1)).ravel()/n; g1[1:]+=.015*b1[1:]
    g2=-np.asarray(X.T@(r2*dm2)).ravel()/n; g2[1:]+=.015*b2[1:]
    gg=-G.T@(r-expit(gate))/n; gg[1:]+=.05*gamma[1:]
    return float(-lp.mean()+pen),np.r_[g1,g2,-np.mean(r*ds1)+.01*lb1,-np.mean(r2*ds2)+.01*lb2,gg]

def fit_tail(X,G,y):
    d=X.shape[1]; bounds1=[(-5,10)]+[(None,None)]*(d-1)+[(np.log(.05),np.log(5))]
    init=np.zeros(d+1); init[0]=np.median(y); init[-1]=np.log(max(.1,np.median(abs(y-np.median(y)))))
    opt=minimize(objective,init,args=(X,G,y,1),jac=True,method='L-BFGS-B',bounds=bounds1,
                 options=dict(maxiter=350,ftol=1e-9,gtol=1e-5,maxls=40))
    if not np.isfinite(opt.fun): raise RuntimeError('T2 non fini')
    b=opt.x[:d]; lb=opt.x[d]; results={}
    for name,g in [('full',G),('noage',np.delete(G,1,axis=1))]:
        trials=[]
        bounds=bounds1[:-1]*2+[(np.log(.05),np.log(5))]*2+[(None,None)]*g.shape[1]
        for shift in (.3,.8):
            b1=b.copy(); b2=b.copy(); b1[0]-=shift; b2[0]+=shift
            gamma=np.zeros(g.shape[1]); gamma[1]=.15
            t=np.r_[b1,b2,lb,lb,gamma]
            fit=minimize(objective,t,args=(X,g,y,2),jac=True,method='L-BFGS-B',bounds=bounds,
                         options=dict(maxiter=350,ftol=1e-9,gtol=1e-5,maxls=40))
            if np.isfinite(fit.fun): trials.append(fit)
        if not trials: raise RuntimeError('T3 non fini')
        best=min(trials,key=lambda z:z.fun); t=best.x.copy(); ng=g.shape[1]
        b1=t[:d]; b2=t[d:2*d]; lbs=t[2*d:2*d+2]; gam=t[-ng:]
        # Étiquettes ordonnées selon la localisation moyenne sur le train.
        if np.mean(X@b1)>np.mean(X@b2):
            b1,b2=b2.copy(),b1.copy(); lbs=lbs[::-1].copy(); gam=-gam
        results[name]=(b1,b2,lbs,gam,{'objective':float(best.fun),'success':bool(best.success),
            'iterations':int(best.nit),'starts':[float(v.fun) for v in trials],
            'start_success':[bool(v.success) for v in trials],
            'scales_points':(np.exp(lbs)*10).tolist(),'gate_coefficients':gam.tolist()})
    return opt.x,dict(success=bool(opt.success),iterations=int(opt.nit),objective=float(opt.fun),
                      scale_points=float(np.exp(opt.x[d])*10)),results

def trunc_cdf(v,mu,lb):
    b=np.exp(lb); return -np.expm1(np.minimum(logcdf(-(v-mu)/b)-logcdf(-(LOW-mu)/b),0))
def predict_tail(X,G,single,mix):
    d=X.shape[1]; m=X@single[:d]; lb=single[d]
    def c1(v): return trunc_cdf(v,m,lb)
    funcs={'single':c1}; gates={}; locations={}
    for key,(b1,b2,lbs,gamma,_) in mix.items():
        g=G if key=='full' else np.delete(G,1,axis=1)
        w=expit(g@gamma); m1=X@b1; m2=X@b2
        def c(v,w=w,m1=m1,m2=m2,lbs=lbs):
            return w*trunc_cdf(v,m1,lbs[0])+(1-w)*trunc_cdf(v,m2,lbs[1])
        funcs[key]=c; gates[key]=w; locations[key]=np.column_stack([m1,m2])*10
    return funcs,gates,locations

def fit_predict(tr,query,gradient_check=False):
    prep=Design(); X,G=prep.fit(tr); Q,H=prep.query(query); y=tr.discount.to_numpy(float)
    assert np.all((y==0)|(y==.3)|(y>.3))
    def prob(x,t,q):
        if len(np.unique(t))<2: return np.full(q.shape[0],float(np.mean(t)))
        return LogisticRegression(C=.1,max_iter=1000,solver='liblinear',random_state=860860).fit(x,t).predict_proba(q)[:,1]
    p0=prob(X,y==0,Q); pos=y>0; pm=prob(X[pos],y[pos]==.3,Q)
    tail=y>.3; xt=X[tail]; gt=G[tail]; yt=y[tail]/10
    if gradient_check:
        rng=np.random.default_rng(860860); d=xt.shape[1]
        for k in (1,2):
            t=rng.normal(0,.05,d+1 if k==1 else 2*d+2+gt.shape[1]); t[0]=1
            if k==2: t[d]=2
            direction=rng.normal(size=len(t)); direction/=np.linalg.norm(direction)
            v,grad=objective(t,xt[:80],gt[:80],yt[:80],k); eps=1e-5
            fd=(objective(t+eps*direction,xt[:80],gt[:80],yt[:80],k)[0]-objective(t-eps*direction,xt[:80],gt[:80],yt[:80],k)[0])/(2*eps)
            assert abs(fd-grad@direction)<1e-4,(k,fd,grad@direction)
    single,info,mix=fit_tail(xt,gt,yt)
    funcs,gates,locations=predict_tail(Q,H,single,mix)
    pred={}; L=p0+(1-p0)*pm
    for key,cdf in funcs.items():
        assert np.max(abs(cdf(LOW)))<1e-8
        ctest=np.array([cdf(v) for v in (.04,.1,.5,1.,3.,10.)])
        assert np.min(np.diff(ctest,axis=0))>-1e-9 and np.max(ctest)<=1+1e-9
        out=np.where(p0>=.5,0.,.3); ix=np.flatnonzero(L<.5)
        # Premier dixième dont la CDF complète atteint 0,5.
        lo=np.full(len(query),3,int); hi=np.full(len(query),1000,int)
        tau=np.divide(.5-L,1-L,out=np.zeros_like(L),where=L<1)
        for _ in range(11):
            mid=(lo+hi)//2; below=cdf((mid+.5)/100)<tau
            lo=np.where(below,mid,lo); hi=np.where(below,hi,mid)
        out[ix]=hi[ix]/10
        assert np.all(cdf((hi+.5)/100)[ix]>=tau[ix]-1e-8)
        pred[key]=out
    diag={'single':info,'mixtures':{k:v[-1] for k,v in mix.items()}}
    return pred,gates,locations,diag

def main():
    start=time.perf_counter(); path=ROOT/'data/train.csv'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==SHA
    cols=pd.read_csv(path,nrows=0).columns
    d=pd.read_csv(path,usecols=[c for c in cols if c!='n_messages'])
    assert len(d)==5000 and d.id.is_unique and 'n_messages' not in d
    it,iv=next(KFold(5,shuffle=True,random_state=220319).split(d))
    with np.load(ROOT/'research/campagne_p45/oof_aligned.npz',allow_pickle=False) as z:
        assert np.array_equal(z['id'],d.id.to_numpy(dtype=str))
        assert np.array_equal(iv,np.flatnonzero(z['fold']==1)); s11=z['adaptive'][iv].copy()
    with np.load(ROOT/'research/campagne_p83_ter/fold_1.npz',allow_pickle=False) as z:
        assert np.array_equal(z['idx'],iv) and np.array_equal(z['train_idx'],it)
        assert np.array_equal(z['id'],d.id.iloc[iv].to_numpy(dtype=str))
        assert np.max(abs(z['T0']-s11))<1e-9; s12=z['T4'].copy()
    tr=d.iloc[it].copy().reset_index(drop=True); q=d.iloc[iv].copy().reset_index(drop=True)
    q['discount']=np.nan
    inner={k:np.full(len(tr),np.nan) for k in ('single','full','noage')}
    inner_info=[]; ext_gates=[]; ext_locations=[]
    for j,(ia,ib) in enumerate(KFold(3,shuffle=True,random_state=860861).split(tr),1):
        assert not np.intersect1d(it[ia],iv).size and not np.intersect1d(ia,ib).size
        query=pd.concat([tr.iloc[ib].assign(discount=np.nan),q],ignore_index=True)
        pr,g,loc,info=fit_predict(tr.iloc[ia].copy().reset_index(drop=True),query,gradient_check=(j==1))
        for k in inner: inner[k][ib]=pr[k][:len(ib)]
        ext_gates.append(g['full'][len(ib):]); ext_locations.append(loc['full'][len(ib):])
        inner_info.append(info)
        print('Sous-pli',j,'terminé',round(time.perf_counter()-start,1),'s',flush=True)
    assert all(np.isfinite(v).all() for v in inner.values())
    pr,g,loc,info=fit_predict(tr,q)
    pred={'T0':s11,'T1':s12,'T2':pr['single'],'T3':pr['full'],'T4':.75*s12+.25*pr['full'],
          'noage':pr['noage'],'blend_noage':.75*s12+.25*pr['noage']}
    assert all(np.isfinite(v).all() and np.all((v>=0)&(v<=100)) for v in pred.values())
    y=d.discount.to_numpy(float)[iv]; sellers=q.seller_id.astype(str).to_numpy()
    flex=q.price_firm.eq(0).to_numpy()
    masks={'all':np.ones(len(q),bool),'old_flex_no_km':flex&q.reg_year.le(2011).to_numpy()&q.km.isna().to_numpy(),
           'flex':flex,'firm':~flex,'dealer':q.seller_type.eq('dealer').to_numpy(),
           'private':q.seller_type.eq('private').to_numpy(),'no_km':q.km.isna().to_numpy()}
    loss={k:abs(y-v) for k,v in pred.items()}
    scores={name:{'n':int(m.sum()),**{k:float(v[m].mean()) for k,v in loss.items()}} for name,m in masks.items() if m.any()}
    contrasts=[('T1','T2'),('T2','T3'),('T1','T3'),('T1','T4'),('noage','T3')]
    codes,labels=pd.factorize(sellers); ng=len(labels); counts=np.bincount(codes,minlength=ng)
    sums=np.stack([np.bincount(codes,weights=loss[a]-loss[b],minlength=ng) for a,b in contrasts])
    rng=np.random.default_rng(860862); draws=[]
    for _ in range(80):
        ix=rng.integers(0,ng,size=(50,ng))
        draws.append((sums[:,ix].sum(axis=2)/counts[ix].sum(axis=1)).T)
    draws=np.concatenate(draws); alpha=.05/(2*len(contrasts))
    comparisons={a+'_'+b:dict(gain=float((loss[a]-loss[b]).mean()),
        ci_corrected=np.quantile(draws[:,j],[alpha,1-alpha]).tolist()) for j,(a,b) in enumerate(contrasts)}
    inner_y=tr.discount.to_numpy(float)
    inner_scores={k:float(abs(inner_y-v).mean()) for k,v in inner.items()}
    inner_old=tr.price_firm.eq(0).to_numpy()&tr.reg_year.le(2011).to_numpy()&tr.km.isna().to_numpy()
    inner_old_scores={k:float(abs(inner_y[inner_old]-v[inner_old]).mean()) for k,v in inner.items()}
    age_bins=np.digitize(s12,[.3,3,8,15]); age_checks={}
    for j in range(5):
        m=(age_bins==j)&flex
        if m.any(): age_checks[str(j)]=dict(n=int(m.sum()),gate_mean=float(g['full'][m].mean()),
            age_gain=float((loss['noage']-loss['T3'])[m].mean()),
            blend_gain=float((loss['T1']-loss['T4'])[m].mean()))
    eg=np.stack(ext_gates); el=np.stack(ext_locations)
    corr=float(np.corrcoef(y-s12,y-pred['T3'])[0,1])
    result=dict(status='complete',seed=220319,fold=1,cpu_affinity_count=CPU,seconds=time.perf_counter()-start,
        scores=scores,comparisons=comparisons,inner_scores=inner_scores,inner_old_scores=inner_old_scores,
        outer_fit=info,inner_fits=inner_info,gate_inner_mean_sd=float(eg.std(axis=0).mean()),
        location_inner_mean_sd=float(el.std(axis=0).mean()),
        residual_corr_s12_t3=corr,opposite_residual_sign=float((np.sign(y-s12)!=np.sign(y-pred['T3'])).mean()),
        mean_abs_prediction_difference=float(abs(s12-pred['T3']).mean()),
        s12_bins_age_ablation=age_checks,gate_summary=dict(mean=float(g['full'].mean()),sd=float(g['full'].std()),
            quantiles=np.quantile(g['full'],[0,.1,.5,.9,1]).tolist()),
        limitations=['Un seul pli externe ; IC conditionnels aux prédictions, sans correction de la recherche historique.',
            'L’ablation retire l’âge explicite de la porte seulement ; les experts et autres variables peuvent informer sur l’âge.',
            'S12 est un comparateur externe, pas une variable des experts. Les tranches S12 sont descriptives.',
            'Les étiquettes des experts sont ordonnées par localisation moyenne ; leur stabilité ne prouve pas des régimes réels.'])
    np.savez_compressed(OUT/'pilot.npz',idx=iv,id=q.id.to_numpy(dtype=str),train_idx=it,
        gate=g['full'],locations=loc['full'],inner_gate=eg,inner_locations=el,**pred)
    dump('results.json',result); dump('status.json',{'status':'complete'})
    print(json.dumps(dict(scores=scores,comparisons=comparisons,seconds=result['seconds']),ensure_ascii=False),flush=True)

if __name__=='__main__': main()
