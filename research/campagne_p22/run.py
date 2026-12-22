"""P22 frozen nested experiment. Official training data only; no submission."""
from __future__ import annotations
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k] = '4' if k == 'OMP_NUM_THREADS' else '1'
from pathlib import Path
import hashlib, json, sys, time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.model_selection import KFold
from kit.research_four_hypotheses import lgb_frame
from research.campagne_01 import validation as val
from research.campagne_p20 import run_p20a as pa
from research.submission8.prepare import predict as s8_predict

OUT=Path(__file__).resolve().parent
SEED=220319
TRAIN_SHA='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
LEVELS=np.array([.05,.10,.20,.35,.50,.65,.80,.90,.95])
PARAMS=dict(n_estimators=150,num_leaves=15,learning_rate=.04,min_child_samples=40,
            reg_lambda=5.,n_jobs=4,verbosity=-1,force_col_wise=True)
LIMIT=40*60

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def check_time(deadline):
    if time.perf_counter() > deadline: raise TimeoutError('P22 budget exhausted')

def features(tr,query,fold):
    q=query.copy(deep=True); q['discount']=np.nan
    seed=SEED+100*fold
    a,b=val.features(tr,q,'deux',seed,False,False)
    (at,bt,gt),(aq,bq,gq),err=pa.ridge_components(tr,q,seed+37,5)
    a=pa.attach(a,at,bt,gt,'S5_A_plus_B'); b=pa.attach(b,aq,bq,gq,'S5_A_plus_B')
    for frame in (a,b):
        dealer=frame.seller_type.eq('dealer').astype(float)
        private=frame.seller_type.eq('private').astype(float)
        photos=frame.n_photos.astype(float); firm=frame.price_firm.astype(float)
        frame['dealer_photos']=dealer*photos; frame['private_photos']=private*photos
        frame['dealer_photos_firm']=dealer*photos*firm; frame['private_photos_firm']=private*photos*firm
    assert err <= pa.TOL
    return a,b,float(err)

def distribution(x,v,y,mask,fold,branch,deadline):
    """Fit sequential heads on mask; all v predictions are external to training."""
    ix=np.flatnonzero(mask); a,b,cats=lgb_frame(x.iloc[ix],v)
    yy=y[ix]; base=SEED+1000*fold+100*branch
    def prob(sub,target,slot):
        check_time(deadline)
        ii=np.flatnonzero(sub); t=target[ii]
        if len(t)==0: return np.zeros(len(v))
        if len(np.unique(t))<2: return np.full(len(v),float(t[0]))
        m=LGBMClassifier(**PARAMS,objective='binary',random_state=base+slot)
        m.fit(a.iloc[ii],t,categorical_feature=cats)
        return m.predict_proba(b)[:,1]
    p0=prob(np.ones(len(yy),bool),(yy==0).astype(int),0)
    pm=prob(yy>0,(yy<=.3).astype(int),1)
    minimal=yy[(yy>0)&(yy<=.3)]
    support,counts=np.unique(minimal,return_counts=True)
    tail=np.flatnonzero(yy>.3)
    if not len(tail):
        tq=np.full((len(v),len(LEVELS)),.3); lo=hi=.3
    else:
        lo=float(yy[tail].min()); hi=float(yy[tail].max()); tq=[]
        for j,level in enumerate(LEVELS):
            check_time(deadline)
            if lo==hi: pred=np.full(len(v),lo)
            else:
                m=LGBMRegressor(**PARAMS,objective='quantile',alpha=float(level),random_state=base+2+j)
                m.fit(a.iloc[tail],yy[tail],categorical_feature=cats)
                pred=m.predict(b)
            tq.append(pred)
        tq=np.sort(np.clip(np.column_stack(tq),lo,hi),axis=1)
    out=np.zeros(len(v)); minimal_mass=(1-p0)*pm
    for i in np.flatnonzero(p0<.5):
        if p0[i]+minimal_mass[i]>=.5 and len(support) and minimal_mass[i]>0:
            u=(.5-p0[i])/minimal_mass[i]
            j=min(int(np.searchsorted(np.cumsum(counts)/counts.sum(),u,side='left')),len(support)-1)
            out[i]=support[j]
        else:
            den=(1-p0[i])*(1-pm[i])
            u=np.clip((.5-p0[i]-minimal_mass[i])/den,0,1) if den>0 else 0.
            out[i]=np.interp(u,np.r_[0.,LEVELS,1.],np.r_[lo,tq[i],hi])
    return out,p0,pm

def main():
    start=time.perf_counter(); deadline=start+LIMIT
    path=ROOT/'data/train.csv'; assert sha(path)==TRAIN_SHA
    d=pd.read_csv(path); assert len(d)==5000 and d.id.is_unique
    assert set(d.seller_type.unique())=={'dealer','private'}
    y=d.discount.to_numpy(float); assert np.isfinite(y).all() and (y>=0).all() and (y<=100).all()
    profile={'rows':len(d),'zero':int((y==0).sum()),'strict_0_03':int(((y>0)&(y<.3)).sum()),
             'minimal_0_03':int(((y>0)&(y<=.3)).sum()),'exact_03':int((y==.3).sum()),
             'minimal_values':np.unique(y[(y>0)&(y<=.3)]).tolist(),
             'seller_type_counts':d.seller_type.value_counts().to_dict(),
             'historical_error':'research_features.py compares seller_type to nonexistent professional; actual dealer'}
    (OUT/'target_profile.json').write_text(json.dumps(profile,indent=2),encoding='utf-8')
    # Verify the unchanged S8 implementation on its archived development fold.
    it,iv=next(KFold(5,shuffle=True,random_state=170319).split(d))
    with np.load(ROOT/'research/campagne_p21/p21a_fixed_oof.npz',allow_pickle=False) as z:
        assert np.array_equal(z['idx'],np.arange(len(d))); expected=z['A_D_50_50'][iv].copy()
    q=d.iloc[iv].copy(); q['discount']=np.nan
    branches=[s8_predict(d.iloc[it].copy(),q,1,m) for m in ('A','historical','diversified')]
    parity=float(np.max(abs((branches[0]+(branches[1]+branches[2])/2)/2-expected)))
    if parity>1e-9: raise AssertionError(f'S8 parity failed {parity}')
    print('S8 parity',parity,flush=True)
    for fold,(it,iv) in enumerate(KFold(5,shuffle=True,random_state=SEED).split(d),1):
        check_time(deadline); t0=time.perf_counter()
        tr=d.iloc[it].copy(); q=d.iloc[iv].copy(); q['discount']=np.nan
        br=[s8_predict(tr,q,fold,m) for m in ('A','historical','diversified')]
        s8=(br[0]+(br[1]+br[2])/2)/2
        a,b,identity=features(tr,q,fold); yy=tr.discount.to_numpy(float)
        neg=tr.price_firm.eq(0).to_numpy()
        fixed,p0f,pmf=distribution(a,b,yy,neg,fold,0,deadline)
        fixed[q.price_firm.eq(1).to_numpy()]=0
        p0f[q.price_firm.eq(1).to_numpy()]=1
        shared,p0s,pms=distribution(a,b,yy,np.ones(len(tr),bool),fold,1,deadline)
        blend=(s8+shared)/2
        assert all(np.isfinite(v).all() for v in (s8,fixed,shared,blend,p0f,pmf,p0s,pms))
        np.savez_compressed(OUT/f'fold_{fold}.npz',idx=iv,s8=s8,fixed=fixed,shared=shared,blend=blend,
                            p0_fixed=p0f,pm_fixed=pmf,p0_shared=p0s,pm_shared=pms)
        print('fold',fold,'seconds',round(time.perf_counter()-t0,1),'identity',identity,
              'mae',*[round(float(abs(y[iv]-p).mean()),5) for p in (s8,fixed,shared,blend)],flush=True)
    (OUT/'run_info.json').write_text(json.dumps({'seed':SEED,'s8_parity_max':parity,
        'train_sha256':TRAIN_SHA,'script_sha256':sha(Path(__file__)),'protocol_sha256':sha(OUT/'PROTOCOLE.md'),
        'params':PARAMS,'levels':LEVELS.tolist(),'seconds':time.perf_counter()-start},indent=2),encoding='utf-8')

if __name__=='__main__': main()
