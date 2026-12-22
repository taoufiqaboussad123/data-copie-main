"""P93: learn the local inverse quantile map from (X, randomized OOF PIT, y).
All fitting is inside each archived outer train; query targets never used.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'deliverables'))
import p92_advanced_spatial_hurdle as old
from build import calc_economic
import numpy as np,pandas as pd
from scipy.special import ndtr,ndtri
from scipy.spatial.distance import cdist
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern,ConstantKernel,WhiteKernel

def matrices(tr,q):
    """Native categorical subset and target-free one-hot frequent makes/models."""
    def raw(d):
        a=old.nonspatial(d)
        a=np.column_stack([a,d.price_firm,d.seller_type.eq('dealer'),d.km.isna(),d.reg_year,
                           d.origin.eq('Import'),d.seats,d.doors])
        return a
    A,B=raw(tr),raw(q)
    # Encode small categories by shared training-fitted one-hots, excluding IDs.
    for c in ['make','model','gearbox','fuel','body_type','origin','city']:
        freq=tr[c].value_counts()
        # reduce sparse vehicle categories for the PIT curve.
        labels=freq[freq >= (30 if c=='model' else 15)].index.tolist()
        for l in labels:
            A=np.column_stack([A,tr[c].eq(l).to_numpy(float)])
            B=np.column_stack([B,q[c].eq(l).to_numpy(float)])
    return A,B

def transport(tr,q,p,t3,s11,local,pit):
    # Fit inverse PIT curve on ALL 4000 outer train rows.  Rank is an input only during curve
    # training; query uses the archived local level or an independently learned target level.
    A,B=matrices(tr,q)
    y=tr.discount.to_numpy(float);pit=np.asarray(pit,float)
    z=ndtri(np.clip(pit,.003,.997))
    # Raw P22 quantile surrogate; monotonic in PIT.
    def aug(a,u):return np.column_stack([a,ndtri(np.clip(u,.003,.997))])
    X=aug(A,pit)
    models=[]
    for logarithm in [False,True]:
        m=HistGradientBoostingRegressor(loss='squared_error',max_iter=160,max_leaf_nodes=15,min_samples_leaf=25,
             l2_regularization=8,learning_rate=.07,monotonic_cst=[0]*A.shape[1]+[1],random_state=9301)
        m.fit(X,np.log1p(y) if logarithm else y)
        models.append((m,logarithm))
    def Q(u):
        preds=[]
        for m,lg in models:
            r=m.predict(aug(B,u));r=np.expm1(r) if lg else r
            preds.append(np.clip(r,0,45))
        return np.mean(preds,axis=0)
    # Learn nonspatial conditional median of PIT in the 4000 rows with group cross-fitting.
    flex=tr.price_firm.eq(0).to_numpy();priv=tr.seller_type.eq('private').to_numpy()
    qflex=q.price_firm.eq(0).to_numpy();qpriv=q.seller_type.eq('private').to_numpy()
    ii=np.flatnonzero(flex);groups=tr.seller_id.to_numpy()
    residual=np.zeros(len(tr));predz=np.zeros(len(q))
    for a,b in GroupKFold(4).split(ii,groups=groups[ii]):
        h=HistGradientBoostingRegressor(loss='quantile',quantile=.5,max_iter=80,max_leaf_nodes=7,
                min_samples_leaf=30,l2_regularization=10,learning_rate=.05,random_state=9302)
        h.fit(A[ii[a]],z[ii[a]])
        residual[ii[b]]=z[ii[b]]-h.predict(A[ii[b]])
        predz+=h.predict(B)/4
    xy=tr[['lat','lon']].to_numpy();qxy=q[['lat','lon']].to_numpy()
    city=tr.city.to_numpy();qc=q.city.to_numpy();qs=q.seller_id.to_numpy()
    gp_level=np.zeros(len(q)); gp_res=np.zeros(len(q));med_res=np.zeros(len(q));med_raw=np.zeros(len(q))
    for c in np.unique(qc):
        i=np.flatnonzero((city==c)&flex&priv); j=np.flatnonzero(qc==c)
        if len(i)<10:raise ValueError(c)
        assert not set(groups[i])&set(qs[j])
        x=xy[i]*100;v=qxy[j]*100;cen=x.mean(0)
        for score,out in [(z,gp_level),(residual,gp_res)]:
            e=score[i];mu=e.mean();sd=max(e.std(),.001)
            ker=ConstantKernel(.2,(.002,3))*Matern([1.,1.],(.15,10),nu=1.5)+WhiteKernel(.8,(.02,3))
            g=GaussianProcessRegressor(kernel=ker,alpha=.005,normalize_y=False,random_state=93).fit(x-cen,(e-mu)/sd)
            out[j]=mu+sd*g.predict(v-cen)
        # Kernel weighted medians, private-only.
        dist=cdist(qxy[j],xy[i])
        weights=np.exp(-.5*(dist/.015)**2)+3/len(i)
        for score,out in [(z,med_raw),(residual,med_res)]:
            order=np.argsort(score[i],kind='stable');ss=score[i][order]
            ww=weights[:,order];cw=np.cumsum(ww,axis=1)
            out[j]=ss[(cw>=cw[:,-1,None]*.5).argmax(1)]
    U={
        'gp':ndtr(gp_level),
        'median':ndtr(med_raw),
        'conditional':ndtr(predz+gp_res),
        'cond_median':ndtr(predz+med_res),
        'nonspatial':ndtr(predz),
    }
    qbase=Q(local)
    out={'curve_anchor':qbase,'curve_median':Q(np.full(len(q),.5)),
         'curve_slope':Q(np.clip(local+.12,0,1))-Q(np.clip(local-.12,0,1))}
    for name,u in U.items():
        u=np.clip(u,.005,.995)
        qq=Q(u)
        # Q(T3 level) approximate. Retain true archived T3 as anchor.
        tnew=t3.copy();tnew[qflex]=np.clip(t3[qflex]+qq[qflex]-qbase[qflex],0,45)
        out['u_'+name]=u;out['q_'+name]=qq;out['trans_'+name]=(s11+tnew)/2
        standalone=p.copy();standalone[qflex]=qq[qflex];out['standalone_'+name]=standalone
    return out
if __name__=='__main__':
    D=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    rows=[]
    for seed in old.SEEDS:
        for f in range(1,6):
            z=np.load(ROOT/f'artifacts/research/campagne_p83_quater_reprise/fold_{seed}_{f}.npz',allow_pickle=False)
            it,iv=z['train_idx'],z['idx']
            assert np.array_equal(D.id.iloc[iv].to_numpy(str),z['id'])
            r=transport(D.iloc[it],D.iloc[iv],z['T4'],z['T3'],z['S11'],z['local_level'],z['pit_train'])
            np.savez_compressed(ROOT/f'p93_work/transport_{seed}_{f}.npz',idx=iv,**r)
            y=D.discount.to_numpy()[iv];base=np.abs(y-z['T4'])
            for k,v in r.items():
                if k.startswith(('trans_','standalone_')):
                    rows.append(dict(seed=seed,fold=f,model=k,mae=np.abs(y-v).mean(),gain=(base-np.abs(y-v)).mean()))
            pd.DataFrame(rows).to_csv(ROOT/'p93_work/transport_results.csv',index=False)
            print(seed,f, sorted([(k,round(np.abs(y-v).mean(),4)) for k,v in r.items() if k.startswith('trans_')],key=lambda x:x[1]),flush=True)
