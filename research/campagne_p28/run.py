"""P28 H1, fully nested post-calibration and median decision ablations."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='4' if k=='OMP_NUM_THREADS' else '1'
from pathlib import Path
import json, time, sys, hashlib
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from kit.data import DATA
from kit.research_four_hypotheses import lgb_frame
from lightgbm import LGBMClassifier, LGBMRegressor
from research.campagne_p22 import run as p22
from research.submission8.prepare import predict as s8_predict
OUT=Path(__file__).resolve().parent
DEADLINE=float('inf')
def check():
    if time.perf_counter()>DEADLINE: raise TimeoutError('P28 compute budget exhausted')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def masked(d):
    q=d.copy(); q['discount']=np.nan
    return q
def median(p0,pm,q,lo,hi):
    low=p0+(1-p0)*pm
    out=np.zeros(len(p0))
    for i in np.flatnonzero(p0<.5):
        if low[i]>=.5: out[i]=.3
        else:
            den=(1-p0[i])*(1-pm[i])
            tau=np.clip((.5-low[i])/den,0,1) if den>0 else 0.
            out[i]=np.interp(tau,np.r_[0.,p22.LEVELS,1.],np.r_[lo[i],q[i],hi[i]])
    return out
def raw(tr,query,fold):
    check(); q=masked(query)
    x,v,identity=p22.features(tr,q,fold)
    a,b,cats=lgb_frame(x,v); y=tr.discount.to_numpy(float)
    assert np.all((y<=0)|(y>=.3)) and ((y>0)&(y<=.3)).any()
    base=p22.SEED+1000*fold+100
    def prob(sub,target,slot):
        check(); ii=np.flatnonzero(sub); t=target[ii]
        if len(t)==0: return np.zeros(len(v))
        if len(np.unique(t))<2: return np.full(len(v),float(t[0]))
        m=LGBMClassifier(**p22.PARAMS,objective='binary',random_state=base+slot)
        m.fit(a.iloc[ii],t,categorical_feature=cats)
        return m.predict_proba(b)[:,1]
    p0=prob(np.ones(len(y),bool),(y==0).astype(int),0)
    pm=prob(y>0,(y<=.3).astype(int),1)
    assert np.array_equal(np.unique(y[(y>0)&(y<=.3)]),np.array([.3]))
    tail=np.flatnonzero(y>.3); lo=float(y[tail].min()); hi=float(y[tail].max())
    qs=[]
    for j,level in enumerate(p22.LEVELS):
        check()
        if lo==hi: pred=np.full(len(v),lo)
        else:
            m=LGBMRegressor(**p22.PARAMS,objective='quantile',alpha=float(level),random_state=base+2+j)
            m.fit(a.iloc[tail],y[tail],categorical_feature=cats); pred=m.predict(b)
        qs.append(pred)
    qq=np.sort(np.clip(np.column_stack(qs),lo,hi),axis=1)
    lo=np.full(len(v),lo); hi=np.full(len(v),hi)
    return dict(p0=p0,pm=pm,q=qq,lo=lo,hi=hi,amount=median(p0,pm,qq,lo,hi))
def combine(parts,n):
    keys=parts[0][1].keys()
    out={}
    for key in keys:
        shape=(n,)+parts[0][1][key].shape[1:]
        a=np.full(shape,np.nan)
        for ix,p in parts: a[ix]=p[key]
        assert np.isfinite(a).all(); out[key]=a
    return out
def logit(p):
    p=np.clip(p,1e-6,1-1e-6)
    return np.log(p/(1-p)).reshape(-1,1)
def calibrator(z,y):
    def fitprob(p,t):
        if len(t)==0: return ('constant',0.)
        if len(np.unique(t))<2: return ('constant',float(np.mean(t)))
        return ('logit',LogisticRegression(C=1.,solver='lbfgs',max_iter=1000).fit(logit(p),t))
    p0=fitprob(z['p0'],y==0); pos=y>0
    pm=fitprob(z['pm'][pos],y[pos]<=.3)
    tail=y>.3
    offsets=np.array([np.quantile(y[tail]-z['q'][tail,j],tau) if tail.any() else 0.
                      for j,tau in enumerate(p22.LEVELS)])
    return p0,pm,offsets
def apply_cal(z,c):
    def apply(p,m):
        return np.full(len(p),m[1]) if m[0]=='constant' else m[1].predict_proba(logit(p))[:,1]
    p0=apply(z['p0'],c[0]); pm=apply(z['pm'],c[1])
    qq=np.sort(np.clip(z['q']+c[2],z['lo'][:,None],z['hi'][:,None]),axis=1)
    return dict(p0=p0,pm=pm,q=qq,lo=z['lo'],hi=z['hi'],
                amount=median(p0,pm,qq,z['lo'],z['hi']))
def design(m,L,limited):
    x=np.minimum(m,20)/10; l=L-.25
    return np.column_stack([np.ones(len(x)),x] if limited else [np.ones(len(x)),x,l,x*l])
def fit_delta(m,L,y,flex,limited=False):
    X=design(m,L,limited)[flex]; r=(y-m)[flex]; n=len(r); lam=.01
    def fg(u):
        xt=X.T@u
        return float(xt@xt/(4*lam*n)-r@u), X@xt/(2*lam*n)-r
    opt=minimize(fg,np.clip(r/.01,-1,1),method='L-BFGS-B',jac=True,
        bounds=[(-1.,1.)]*n,options=dict(maxiter=5000,ftol=1e-14,gtol=1e-9,maxls=50))
    u=opt.x; beta=X.T@u/(2*lam*n)
    primal=np.mean(abs(r-X@beta))+lam*(beta@beta)
    dual=(r@u)/n-(beta@beta)*lam
    gap=float(primal-dual)
    if not np.isfinite(gap) or gap>1e-4: raise RuntimeError(f'LAD dual gap {gap}, {opt.message}')
    return beta,gap
def correct(m,L,beta,flex,limited=False):
    d=np.clip(design(m,L,limited)@beta,-2,2)
    ans=m.copy(); ans[flex]=np.clip(m[flex]+d[flex],0,100)
    return ans
def low(z): return z['p0']+(1-z['p0'])*z['pm']
def mixed(s,z): return .75*s+.25*z['amount']
def outer(tr,q,fold,ref_s,ref_p):
    n=len(tr); yy=tr.discount.to_numpy(float)
    bases=[]; rawparts=[]; calparts=[]; s_parts=[]
    for j,(ia,ib) in enumerate(KFold(2,shuffle=True,random_state=280000+fold).split(tr)):
        check(); ti=tr.iloc[ia].copy(); qi=masked(tr.iloc[ib])
        subparts=[]
        for k,(sa,sb) in enumerate(KFold(2,shuffle=True,random_state=281000+10*fold+j).split(ti)):
            z=raw(ti.iloc[sa],ti.iloc[sb],2000+100*fold+10*j+k)
            subparts.append((sb,z))
        sub=combine(subparts,len(ti)); cal=calibrator(sub,ti.discount.to_numpy(float))
        del subparts,sub
        z=raw(ti,qi,1000+100*fold+10*j)
        c=apply_cal(z,cal)
        ss=[s8_predict(ti,qi,1000+100*fold+10*j,mode) for mode in ('A','historical','diversified')]
        s=(ss[0]+(ss[1]+ss[2])/2)/2
        rawparts.append((ib,z)); calparts.append((ib,c)); s_parts.append((ib,s))
        print('outer',fold,'inner',j+1,'done',flush=True)
    z=combine(rawparts,n); c=combine(calparts,n)
    s=np.full(n,np.nan)
    for ix,p in s_parts: s[ix]=p
    assert np.isfinite(s).all()
    # Final calibrator uses only OOF predictions made within the outer train.
    cal=calibrator(z,yy)
    ext=raw(tr,q,fold)
    parity=float(abs(ext['amount']-ref_p).max())
    if parity>1e-9: raise AssertionError(f'P22 outer parity {fold}: {parity}')
    ec=apply_cal(ext,cal)
    m=mixed(s,z); mc=mixed(s,c); em=.75*ref_s+.25*ref_p; emc=mixed(ref_s,ec)
    L=low(z); Lc=low(c); eL=low(ext); eLc=low(ec)
    flex=tr.price_firm.to_numpy()==0; ef=q.price_firm.to_numpy()==0
    b0,g0=fit_delta(m,L,yy,flex,True); b1,g1=fit_delta(m,L,yy,flex)
    b2,g2=fit_delta(mc,Lc,yy,flex,True); b3,g3=fit_delta(mc,Lc,yy,flex)
    probonly=dict(ext,p0=ec['p0'],pm=ec['pm'])
    probonly['amount']=median(probonly['p0'],probonly['pm'],ext['q'],ext['lo'],ext['hi'])
    qonly=dict(ext,q=ec['q'])
    qonly['amount']=median(ext['p0'],ext['pm'],ec['q'],ext['lo'],ext['hi'])
    pred=dict(s9=em,prob_cal=mixed(ref_s,probonly),quant_cal=mixed(ref_s,qonly),
       both_cal=emc,limited=correct(em,eL,b0,ef,True),integrated=correct(em,eL,b1,ef),
       cal_limited=correct(emc,eLc,b2,ef,True),combined=correct(emc,eLc,b3,ef))
    pred['blend']=(em+pred['combined'])/2
    # H1 changes decisions only for negotiable listings. Freeze the historical
    # S9 prediction on firm-price rows, including calibration-only ablations.
    for name in pred:
        pred[name][~ef]=em[~ef]
    diag={f'coef_{i}':v.tolist() for i,v in enumerate((b0,b1,b2,b3))}
    diag.update(parity_max=parity,dual_gaps=[g0,g1,g2,g3])
    aux={**{'raw_'+k:v for k,v in ext.items()},**{'cal_'+k:v for k,v in ec.items()}}
    return pred,aux,diag
def main():
    global DEADLINE
    start=time.perf_counter(); DEADLINE=start+2920
    assert sha(DATA/'train.csv')=='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
    if list(OUT.glob('fold_*.npz')): raise FileExistsError('P28 results already exist')
    d=pd.read_csv(DATA/'train.csv'); times=[]; diagnostics=[]
    for fold,(it,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1):
        check(); t0=time.perf_counter()
        with np.load(ROOT/f'research/campagne_p22/fold_{fold}.npz',allow_pickle=False) as z:
            assert np.array_equal(z['idx'],iv); s=z['s8'].copy(); p=z['shared'].copy()
            p0=z['p0_shared'].copy(); pm=z['pm_shared'].copy()
        pred,aux,diag=outer(d.iloc[it].copy(),masked(d.iloc[iv]),fold,s,p)
        assert np.max(abs(aux['raw_p0']-p0))<1e-9 and np.max(abs(aux['raw_pm']-pm))<1e-9
        assert all(np.isfinite(v).all() for v in [*pred.values(),*aux.values()])
        np.savez_compressed(OUT/f'fold_{fold}.npz',idx=iv,**pred,**aux)
        times.append(time.perf_counter()-t0); diagnostics.append(diag)
        (OUT/'progress.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,
          fold_seconds=times,diagnostics=diagnostics),indent=2),encoding='utf-8')
        print('fold',fold,'seconds',round(times[-1],1),'total',round(time.perf_counter()-start,1),flush=True)
    info=dict(seconds=time.perf_counter()-start,fold_seconds=times,diagnostics=diagnostics,
      seed=220319,script_sha256=sha(Path(__file__)),protocol_sha256=sha(OUT/'PROTOCOLE.md'),
      reserved_seeds_used=[],train_sha256=sha(DATA/'train.csv'),levels=p22.LEVELS.tolist(),
      prior_interrupted_seconds_upper_bound=270,remaining_budget_at_start=2920,inner_outer_subfolds=2)
    (OUT/'run_info.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
if __name__=='__main__': main()
