"""P96 hierarchical distribution calibration: 4000 prior + 800 calibration.
No P94/P95 values used for learning on any outer calibration row. P95 is only a query-side blend.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'deliverables/P95'));sys.path.insert(0,str(ROOT/'p95_work'))
from aligned import matrices_for
from p95_core import *
from calibration import design,median,param_cdf
from tail_specialist import fit_distribution
from scipy.special import logit,expit
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
CUT=np.array([0,.3,.6,1.,1.5,2.,3.,4.,5.,6.,8.,10.,12.,15.,18.,22.,28.,36.,45.])

def prior(C,y,p,D,pv,T4,t3,s11):
    r=len(CUT)
    def xx(a,p):
        c=np.tile(CUT,len(a));v=np.repeat(p,r)
        return np.column_stack([np.repeat(a,r,axis=0),c,np.log1p(c),c-v,np.log1p(c)-np.log1p(v)])
    m=HistGradientBoostingClassifier(max_iter=135,max_leaf_nodes=19,min_samples_leaf=90,l2_regularization=15,
         learning_rate=.055,monotonic_cst=[0]*C.shape[1]+[1]*4,random_state=95)
    m.fit(xx(C,p),(y[:,None]<=CUT).ravel())
    def pred(pa):
        da=D.copy();da[:,:3]=np.maximum(0,da[:,:3]+(pa-pv)[:,None])
        F=np.maximum.accumulate(m.predict_proba(xx(da,pa))[:,1].reshape(len(D),r),axis=1)
        return F
    F1=pred(T4);F2=pred(pv);F3=pred(.5*(T4+pv))
    # Distribution prior for missing mileage, with no P94 or outer labels.
    Ft=fit_distribution(C,y,p,D,pv,'log',weight=3.)
    Ft=np.array([np.interp(CUT,GRID,x) for x in Ft])
    miss=D[:,5].astype(bool)
    # Prior can represent both a smooth parametric tail and an anchored flexible ordinal distribution.
    Fc=np.where(miss[:,None],.55*Ft+.45*F3,.15*Ft+.5*F1+.35*F3)
    return np.stack([F1,F2,F3,Ft,Fc],axis=1)

def basis(a,b):
    im=SimpleImputer(strategy='median');x=im.fit_transform(a);v=im.transform(b)
    sc=StandardScaler().fit(x);x=np.clip(sc.transform(x),-4,4);v=np.clip(sc.transform(v),-4,4)
    return x,v

def calibrate(F,y,A,T4,T3,S11,B,FT,T4q,T3q,S11q,lam=.08,weighted=False):
    """Logit prior plus smooth regularized correction. Training labels only for calibration rows."""
    x,v=basis(A,B)
    def build(x,F,p,t,s):
        r=len(CUT);c=np.tile(CUT,len(x));lc=np.log1p(c);l=(lc-1.6)/1.25
        pp=np.repeat(p,r);tt=np.repeat(t,r);ss=np.repeat(s,r);xx=np.repeat(x,r,axis=0)
        # Different priors: each is an honest prediction by a model trained only on the 4000 references.
        fs=logit(np.clip(F,.002,.998));ff=fs.reshape(-1,r) if False else fs.transpose(0,2,1).reshape(-1,fs.shape[1])
        offset=ff[:,4]
        # Compact bias terms and their threshold interactions, no query labels.
        z=np.column_stack([np.ones(len(c)),xx,.6*np.maximum(xx,0),c/15,lc,(c-pp)/10,
              lc-np.log1p(pp),(c-tt)/10,(c-ss)/10,(c==0),(c==.3),ff[:,:4]-offset[:,None],
              offset,.45*xx[:, :min(20,xx.shape[1])]*l[:,None],.4*xx[:,:min(12,xx.shape[1])]*(c==0)[:,None],
              .5*xx[:,:min(12,xx.shape[1])]*(c==.3)[:,None]])
        return z,offset
    Z,o=build(x,F,T4,T3,S11);Q,oq=build(v,FT,T4q,T3q,S11q)
    target=(y[:,None]<=CUT).ravel().astype(float)
    w=np.ones(len(target))
    if weighted:w=.25+2.*np.exp(-.5*(o/1.5)**2)
    w=w/w.mean();pen=np.ones(Z.shape[1]);pen[0]=.1
    # Fit ridge correction around zero, so lambda controls strength of update around prior.
    def fun(theta):
        zz=o+Z@theta;pr=expit(zz);loss=np.mean(w*(np.logaddexp(0,zz)-target*zz))+lam*(pen@theta**2)
        grad=Z.T@(w*(pr-target))/len(target)+2*lam*pen*theta
        return loss,grad
    opt=minimize(fun,np.zeros(Z.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':250,'ftol':1e-10})
    ff=np.maximum.accumulate(expit(oq+Q@opt.x).reshape(len(B),len(CUT)),axis=1)
    return np.array([np.interp(GRID,CUT,f) for f in ff])

def run(job):
    s,f=job;d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    t,iv,A,C,p,B,D,pv,y,T4=matrices_for(s,f,d)
    z=np.load(ROOT/f'artifacts/research/campagne_p83_quater_reprise/fold_{s}_{f}.npz')
    T3=z['T3'];S11=z['S11'];loc=z['local_level'];g=d.seller_id.iloc[iv].to_numpy();yv=d.discount.iloc[iv].to_numpy()
    ref=pd.read_csv(ROOT/f'deliverables/P95/oof_{s}.csv').set_index('idx').loc[iv]
    F=prior(C,y,p,D,pv,T4,T3,S11)
    # Calibration with compact profile + selected economic/spatial fields, and prior probabilities.
    X=np.column_stack([D[:,:30],D[:,30:37],D[:,37:55],loc,z['neighbors'],T4,T3,S11])
    pred={k:median(np.array([np.interp(GRID,CUT,r) for r in F[:,i,:]])) for i,k in enumerate(['priT4','priSurr','priMix','priTail','priPool'])}
    coverage=np.zeros(len(iv),int)
    for a,b in GroupKFold(5).split(iv,groups=g):
        assert not set(g[a])&set(g[b]);coverage[b]+=1
        for name,lam,wt in [('shrink',.15,False),('medium',.05,False),('weak',.015,False),('focused',.08,True),('focusedstrong',.2,True)]:
            ff=calibrate(F[a],yv[a],X[a],T4[a],T3[a],S11[a],X[b],F[b],T4[b],T3[b],S11[b],lam,wt)
            pred.setdefault(name,np.zeros(len(iv)))[b]=median(ff)
        # direct residual calibration of prior median, low capacity.
        pr=pred['priPool'];x=np.column_stack([X,np.log1p(pr),F[:,4,:]])
        m=HistGradientBoostingRegressor(loss='quantile',quantile=.5,max_iter=90,max_leaf_nodes=7,min_samples_leaf=30,
            learning_rate=.05,l2_regularization=10,random_state=96).fit(x[a],yv[a]-pr[a])
        pred.setdefault('direct',np.zeros(len(iv)))[b]=np.maximum(0,pr[b]+m.predict(x[b]))
    assert (coverage==1).all()
    out=pd.DataFrame(dict(idx=iv,fold=f,y=yv,P94=ref.P94.to_numpy(),P95=ref.P95.to_numpy(),T4=T4,**pred))
    out.to_csv(ROOT/f'p96_work/bayes_{s}_{f}.csv',index=False)
    np.savez_compressed(ROOT/f'p96_work/prior_{s}_{f}.npz',idx=iv,F=F,X=X)
    print(s,f,' '.join(f'{k}:{abs(yv-v).mean():.5f}' for k,v in pred.items()),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=5) as ex:list(ex.map(run,[(s,f) for s in (84471613,84471614) for f in range(1,6)]))
