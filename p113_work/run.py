import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R/'p112_work'));from audit_transfer import ci,d,seeds
sys.path.insert(0,str(R/'p93_work'))
from trial import design,CUTS
import numpy as np,pandas as pd
from scipy.special import logit
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
O=R/'deliverables/P113';D=R/'p113_work';prev=pd.read_csv(R/'deliverables/P112/P112_PILOT_OOF.csv')
def fit(A,p,y,B,pv,ft,fq,zt,zq,rt,rq,add):
    a,b=design(A,B)
    if add:
        imp=SimpleImputer(strategy='median');az=imp.fit_transform(zt);bz=imp.transform(zq);sc=StandardScaler().fit(az)
        aa=np.clip(sc.transform(az),-5,5);bb=np.clip(sc.transform(bz),-5,5)
        a=np.c_[a,.5*aa];b=np.c_[b,.5*bb]
    def expand(x,p,F,reg):
        r=len(CUTS);t=np.tile(CUTS,len(x));p=np.repeat(p,r)
        a=np.repeat(x,r,axis=0);lt=np.log1p(t);lp=np.log1p(p);xcut=(lt-1.7)/1.3
        main=np.column_stack([t/10,lt,(t-p)/10,lt-lp,(t==0),(t==.3)])
        s=a[:,[1,2,4,5,6,7,8,14,15,16,18,19,20,21]]
        design=np.column_stack([a,main,.5*s*xcut[:,None],.5*np.maximum(xcut,0)[:,None]*s])
        if add:
            z=logit(np.clip(F.ravel(),.001,.999))/3
            reg=np.repeat(reg,r,axis=0)
            design=np.c_[design,z,.5*z[:,None]*reg,.5*z*xcut]
        return design
    lab=(np.repeat(y,len(CUTS))<=np.tile(CUTS,len(y))).astype(int)
    m=LogisticRegression(C=.4,max_iter=400,fit_intercept=False).fit(expand(a,p,ft,rt),lab,sample_weight=np.full(len(lab),1/len(CUTS)))
    f=np.maximum.accumulate(m.predict_proba(expand(b,pv,fq,rq))[:,1].reshape(len(b),-1),axis=1)
    med=np.array([0 if x[0]>=.5 else .3 if x[1]>=.5 else np.interp(.5,x,CUTS) for x in f])
    return med,f,int(m.n_iter_[0])
rows=[];all_out=[]
for s in seeds:
    r=prev[prev.seed==s].copy().reset_index(drop=True);idx=r.idx.to_numpy();q=d.iloc[idx]
    with np.load(R/f'p93_work/feature_{s}_1.npz',allow_pickle=False) as z:
        assert np.array_equal(z['idx'],idx) and np.array_equal(z['id'],r.id.to_numpy())
        A=np.c_[z['S'],z['E'],z['L']];p=z['p']
    with np.load(R/f'p112_work/import/p110_hist_{s}_1/fresh_cdf.npz',allow_pickle=False) as z:
        assert np.array_equal(z['iv'],idx)
        F=np.array([np.interp(CUTS,z['grid'],f) for f in z['F_context']])
        qq=z['raw_q'];Z=np.c_[r.fresh_context, r.fresh_context-r.fresh_raw, F[:,0],F[:,1], qq[:,-2]-qq[:,1]]
    reg=np.c_[q.price_firm.eq(1),q.seller_type.eq('dealer'),q.km.isna()].astype(float)
    for k in ['ctrl','aug']:r[k]=np.nan
    take=np.zeros(len(idx),int);Fctrl=np.zeros((len(idx),len(CUTS)));Faug=Fctrl.copy()
    for j,(a,b) in enumerate(GroupKFold(5).split(A,groups=r.seller_id),1):
        assert not set(r.seller_id.iloc[a])&set(r.seller_id.iloc[b]) and not set(a)&set(b)
        take[b]+=1
        for key,add,fs in [('ctrl',False,Fctrl),('aug',True,Faug)]:
            pred,fc,nit=fit(A[a],p[a],r.y.to_numpy()[a],A[b],p[b],F[a],F[b],Z[a],Z[b],reg[a],reg[b],add)
            r.loc[b,key]=pred;fs[b]=fc
            print(s,j,key,'nit',nit,flush=True)
    assert (take==1).all() and np.isfinite(r[['ctrl','aug']]).all().all()
    r['transfer']=np.clip(r.P104T+.5*np.where(q.price_firm.eq(0),r.aug-r.ctrl,0),0,100)
    r['seed']=s
    np.savez_compressed(D/f'cdf_{s}.npz',idx=idx,cuts=CUTS,ctrl=Fctrl,aug=Faug)
    all_out.append(r)
r=pd.concat(all_out,ignore_index=True);r.to_csv(O/'P113_OOF.csv',index=False)
for s,q in [('pooled',r),*list(r.groupby('seed'))]:
    for m,c in [('aug','ctrl'),('transfer','P104T')]:
        e=abs(q.y-q[m]);ref=abs(q.y-q[c]);g=ref-e;l,h=ci(q,g)
        rows.append(dict(scope=s,model=m,control=c,mae=e.mean(),control_mae=ref.mean(),gain=g.mean(),ci_lo=l,ci_hi=h,n=len(q),n_unique=q.idx.nunique()))
pd.DataFrame(rows).to_csv(O/'P113_RESULTS.csv',index=False);print(pd.DataFrame(rows).to_string(index=False),flush=True)
