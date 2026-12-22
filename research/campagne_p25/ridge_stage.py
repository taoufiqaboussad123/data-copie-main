"""Optional nested Ridge-alpha stage, gated solely by remaining wall time."""
from pathlib import Path
import json, time
from research.campagne_p25 import run as r
import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from research.campagne_01 import decote as dec
from research.campagne_01.distribution import inner_splits
from kit.data import DATA

ALPHAS=(1.5,.5,5.,15.)
def ridge_values(tr,q,seed,n,alpha,mode):
    z,w=dec.normalized(tr,'deux'),dec.normalized(q,'deux')
    df,dq=dec.design(tr),dec.design(q)
    lp=np.log(z.price_mad.to_numpy(float)); lq=np.log(w.price_mad.to_numpy(float))
    lr=np.log1p(-tr.discount.to_numpy(float)/100)
    net=np.log(z.price_mad.to_numpy(float)*(1-tr.discount.to_numpy(float)/100))
    targets=(lp,lr) if mode=='A' else (net,)
    oo=[np.full(len(tr),np.nan) for _ in targets]; ext=[[] for _ in targets]
    for ia,ib in inner_splits(tr,seed,False,n):
        r.check()
        enc=DictVectorizer()
        a=enc.fit_transform([df[k] for k in ia])
        h=enc.transform([df[k] for k in ib]+dq)
        for k,t in enumerate(targets):
            p=Ridge(alpha=alpha,solver='lsqr',tol=1e-6).fit(a,t[ia]).predict(h)
            oo[k][ib]=p[:len(ib)]; ext[k].append(p[len(ib):])
    ex=[np.mean(e,axis=0) for e in ext]
    if mode=='A':
        return {'aux_A':(lp-oo[0],lq-ex[0]),'aux_B':(-oo[1],-ex[1])}
    return {'marge_aux':(lp-oo[0],lq-ex[0])}

def change(b,tr,q,fold,mode,alpha):
    if alpha==1.5: return b,0.
    offset=r.pd20.OFFSET if mode=='diversified' else 0
    seed=r.SEED+100*fold
    def replace(x,v,ti,qi,rs,n):
        xx=x.copy(); vv=v.copy()
        vals=ridge_values(ti,qi,rs+37+(0 if mode=='A' else offset),n,alpha,mode)
        shifts=[]
        for col,(a,c) in vals.items():
            shifts.extend(abs(xx[col].to_numpy()-a).tolist())
            xx[col]=a; vv[col]=c
        return xx,vv,float(np.mean(shifts))
    x,v,shift=replace(b['x'],b['v'],tr,q,seed,5)
    subs=[]
    flex=b['flex']
    split=list(inner_splits(tr.iloc[flex],r.SEED+707+fold+offset,False,3))
    for j,(xf,xv,y,idx) in enumerate(b['subs']):
        ia,ib=split[j]; ti=tr.iloc[flex[ia]].copy(); qi=tr.iloc[flex[ib]].copy()
        xx,vv,_=replace(xf,xv,ti,qi,r.SEED+10000*fold+j,3)
        subs.append((xx,vv,y,idx))
    return dict(b,x=x,v=v,subs=subs),shift

def variants(tr,q,fold,alpha):
    bs=r.make_bundles(tr,q,fold)
    return bs
def adjusted(bs,tr,q,fold,alpha):
    changed=[]; shifts=[]
    for b,mode in zip(bs,r.MODES):
        c,s=change(b,tr,q,fold,mode,alpha); changed.append(c); shifts.append(s)
    return changed,float(np.mean(shifts))

def main():
    info=json.loads((r.OUT/'run_info.json').read_text())
    remaining=info['remaining_budget_at_start']-info['seconds']
    # Rebuilding all raw features plus four alpha fits is conservatively costed at
    # 1.25 times the completed capacity stage. No external score enters this gate.
    estimate=1.25*info['seconds']+20
    gate=dict(remaining_seconds=remaining,estimated_seconds=estimate,launched=estimate<remaining)
    (r.OUT/'ridge_gate.json').write_text(json.dumps(gate,indent=2),encoding='utf-8')
    if not gate['launched']:
        print('Ridge stage deferred by compute budget',flush=True); return
    global_start=time.perf_counter(); r.DEADLINE=global_start+remaining-10
    d=pd.read_csv(DATA/'train.csv'); assert r.sha(DATA/'train.csv')==r.TRAIN_SHA
    if list(r.OUT.glob('ridge_fold_*.npz')): raise FileExistsError('Ridge outputs exist')
    records=[]
    for fold,(it,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1):
        r.check(); tr=d.iloc[it].copy(); q=d.iloc[iv].copy(); q['discount']=np.nan
        cfg=tuple(info['records'][fold-1]['chosen'])
        losses={a:[] for a in ALPHAS}; shifts={a:[] for a in ALPHAS}
        for j,(ia,ib) in enumerate(KFold(3,shuffle=True,random_state=250000+fold).split(tr)):
            ti=tr.iloc[ia].copy(); qi=tr.iloc[ib].copy(); qi['discount']=np.nan
            f=100+10*fold+j; bs=r.make_bundles(ti,qi,f)
            for a in ALPHAS:
                ab,s=adjusted(bs,ti,qi,f,a); p,_=r.predict(ab,cfg)
                losses[a].extend(abs(tr.discount.to_numpy(float)[ib]-p).tolist()); shifts[a].append(s)
            del bs,ab
        chosen=min(ALPHAS,key=lambda a:(np.mean(losses[a]),ALPHAS.index(a)))
        if chosen==1.5:
            with np.load(r.OUT/f'fold_{fold}.npz',allow_pickle=False) as z: p=z['optimized'].copy()
        else:
            bs=r.make_bundles(tr,q,fold); ab,_=adjusted(bs,tr,q,fold,chosen); p,_=r.predict(ab,cfg)
        np.savez_compressed(r.OUT/f'ridge_fold_{fold}.npz',idx=iv,optimized=p)
        records.append(dict(fold=fold,alpha=chosen,inner_mae={str(a):float(np.mean(losses[a])) for a in ALPHAS},
                            inner_aux_mean_abs_change={str(a):float(np.mean(shifts[a])) for a in ALPHAS}))
        print('ridge fold',fold,'elapsed',round(time.perf_counter()-global_start,1),flush=True)
    (r.OUT/'ridge_info.json').write_text(json.dumps(dict(records=records,seconds=time.perf_counter()-global_start,
         script_sha256=r.sha(Path(__file__)),alphas=ALPHAS),indent=2),encoding='utf-8')
if __name__=='__main__': main()
