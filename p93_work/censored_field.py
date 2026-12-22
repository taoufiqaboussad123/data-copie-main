"""Positive-concession latent field with an explicit left-censoring likelihood.
The .3 atom is modeled as censoring of a continuous latent log1p amount;
this is a predictive hypothesis, not a proven data generating process.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'deliverables'))
import p92_advanced_spatial_hurdle as old
from pit_transport import matrices
import numpy as np,pandas as pd
from scipy.special import log_ndtr,ndtr
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.ensemble import HistGradientBoostingRegressor

def censored(tr,q):
    sel=tr.seller_type.eq('private')&tr.price_firm.eq(0)&tr.discount.gt(0)
    t=tr.loc[sel].reset_index(drop=True)
    assert t.seller_id.is_unique and not set(t.seller_id)&set(q.seller_id)
    A,B=matrices(t,q)
    y=np.log1p(t.discount.to_numpy(float));floor=np.log1p(.3);atom=t.discount.eq(.3).to_numpy()
    # Cross-fitted non-spatial predictor; omit city one-hots? matrices includes city,
    # which is permissible as baseline; exact coordinates excluded.
    hat=np.zeros(len(t));hv=np.zeros(len(q))
    for a,b in KFold(4,shuffle=True,random_state=93).split(t):
        m=HistGradientBoostingRegressor(loss='squared_error',max_iter=90,max_leaf_nodes=12,min_samples_leaf=20,
             l2_regularization=8,learning_rate=.06,random_state=93)
        m.fit(A[a],y[a]);hat[b]=m.predict(A[b]);hv+=m.predict(B)/4
    imp=SimpleImputer(strategy='median');aa=imp.fit_transform(A);bb=imp.transform(B)
    # Raw controls + compact HGB location anchor. Shrink sparse dummy columns rather than
    # standardizing rare categories to very large values.
    nraw=28
    sc=StandardScaler().fit(aa[:,:nraw])
    def nonspat(x,h):
        a=np.clip(sc.transform(x[:,:nraw]),-4,4)
        return np.column_stack([np.ones(len(x)),h,a,x[:,nraw:]])
    aa=nonspat(aa,hat);bb=nonspat(bb,hv)
    xy=t[['lat','lon']].to_numpy();qxy=q[['lat','lon']].to_numpy();city=t.city.to_numpy();qc=q.city.to_numpy()
    G=[];H=[]
    # Fit two physical coordinate scales and learn their coefficients jointly,
    # with locality per city and weighted intercepts.
    for c in np.unique(city):
        i=np.flatnonzero(city==c);j=np.flatnonzero(qc==c)
        ncent=min(18,max(5,len(i)//15))
        centers=KMeans(n_clusters=ncent,n_init=3,random_state=93).fit(xy[i]*100).cluster_centers_
        for scale in [.7,1.8]:
            a=np.zeros((len(t),ncent));b=np.zeros((len(q),ncent))
            a[i]=np.exp(-.5*(cdist(xy[i]*100,centers)/scale)**2)
            b[j]=np.exp(-.5*(cdist(qxy[j]*100,centers)/scale)**2)
            G.append(a);H.append(b)
    G=np.column_stack(G);H=np.column_stack(H)
    Z=np.column_stack([aa,G]);V=np.column_stack([bb,H])
    scaleidx=[0,1,2,3,4,5,6,7,8,9,15,20]
    W=aa[:,scaleidx];Wv=bb[:,scaleidx]
    n,m=Z.shape[1],W.shape[1]
    pen=np.r_[.0005,.005,np.full(aa.shape[1]-2,.035),np.full(G.shape[1],.008)]
    pen2=np.r_[.0005,np.full(m-1,.045)]
    def fg(w):
        mu=Z@w[:n];raw=W@w[n:];ls=np.clip(raw,-2.5,1.5);sd=np.exp(ls)
        r=(y-mu)/sd;a=(floor-mu)/sd
        lp=log_ndtr(a);mills=np.exp(np.clip(-.5*a*a-.5*np.log(2*np.pi)-lp,-30,20))
        loss=np.where(atom,-lp,ls+.5*r*r)
        gmu=np.where(atom,mills/sd,-r/sd)
        gls=np.where(atom,mills*a,1-r*r)*((raw>-2.5)&(raw<1.5))
        val=loss.mean()+np.sum(pen*w[:n]**2)+np.sum(pen2*w[n:]**2)
        grad=np.r_[Z.T@gmu/len(y)+2*pen*w[:n],W.T@gls/len(y)+2*pen2*w[n:]]
        return val,grad
    w=np.zeros(n+m);w[1]=1.;w[n]=-.3
    fit=minimize(fg,w,jac=True,method='L-BFGS-B',options={'maxiter':1000,'ftol':1e-10})
    if not np.isfinite(fit.fun):raise RuntimeError('Nonfinite Tobit')
    mu=V@fit.x[:n];sd=np.exp(np.clip(Wv@fit.x[n:],-2.5,1.5))
    field=H@fit.x[aa.shape[1]:n]
    pa=ndtr((floor-mu)/sd)
    return {'censor_field':field,'censor_atom':pa,'censor_mu':mu,'censor_sd':sd,
            'censor_median':np.expm1(np.maximum(floor,mu)),
            'censor_q25':np.expm1(np.maximum(floor,mu-.67448975*sd))}
if __name__=='__main__':
    D=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    from sklearn.metrics import roc_auc_score,brier_score_loss
    rows=[]
    for seed in old.SEEDS:
        for f in range(1,6):
            z=np.load(ROOT/f'artifacts/research/campagne_p83_quater_reprise/fold_{seed}_{f}.npz',allow_pickle=False)
            it,iv=z['train_idx'],z['idx'];q=D.iloc[iv]
            r=censored(D.iloc[it],q)
            np.savez_compressed(ROOT/f'p93_work/censored_{seed}_{f}.npz',idx=iv,**r)
            mask=(q.seller_type.eq('private')&q.price_firm.eq(0)&q.discount.gt(0)).to_numpy()
            y=q.discount.to_numpy()[mask]
            row=dict(seed=seed,fold=f,auc=roc_auc_score(y==.3,r['censor_atom'][mask]),brier=brier_score_loss(y==.3,r['censor_atom'][mask]),
                mae=np.mean(np.abs(y-r['censor_median'][mask])))
            rows.append(row);pd.DataFrame(rows).to_csv(ROOT/'p93_work/censored_results.csv',index=False)
            print(row,flush=True)
