"""Fresh deterministic seller-disjoint split, raw-only structural comparison.
Not a new independent dataset and NOT a reconstruction/comparison of P100:
all labels were used historically, and P100 inherited feature pipeline cannot
be reproduced on this split without its historical anchors.
"""
import os,sys
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'p99_work'));sys.path.insert(0,str(ROOT/'p100_work'))
from structural import *
from tobit import transform
from hotspot import geom
from modulated import fit_field2
from jointfield import fit as jointfit
from pressure import crossfit
from sklearn.model_selection import GroupShuffleSplit
import json,time
def design(tr,q,F,Fq):
    a,b,ca,cb=raw_design(tr,q);g,h,ga,gb,xy,xq=geo_basis(tr,q)
    im=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True);A=im.fit_transform(np.c_[a,ga]);B=im.transform(np.c_[b,gb]);sc=StandardScaler().fit(A);A=np.clip(sc.transform(A),-4,4);B=np.clip(sc.transform(B),-4,4)
    im=SimpleImputer(strategy='median',keep_empty_features=True);f=im.fit_transform(F);fq=im.transform(Fq);sc=StandardScaler().fit(f);f=np.clip(sc.transform(f),-4,4);fq=np.clip(sc.transform(fq),-4,4)
    X=np.c_[np.ones(len(A)),A,ca*.8,.6*np.maximum(A[:,:18],0),.6*np.maximum(-A[:,:18],0),f*.6]
    V=np.c_[np.ones(len(B)),B,cb*.8,.6*np.maximum(B[:,:18],0),.6*np.maximum(-B[:,:18],0),fq*.6]
    def profile(t):
        age=(2019-t.reg_year.to_numpy(float)-10)/8;km=np.nan_to_num((np.log1p(t.km.to_numpy(float))-10.5)/2,nan=0);lp=normalize(t)-11
        dealer=t.seller_type.eq('dealer').to_numpy(float);firm=t.price_firm.to_numpy(float);miss=t.km.isna().to_numpy(float)
        return np.c_[np.ones(len(t)),dealer,firm,miss,np.clip(age,-2,2)*.7,np.clip(km,-2,2)*.65,np.clip(lp,-2,2)*.7,(1-dealer)*(1-firm)*np.clip(age,-2,2)*.6]
    P,Pq=profile(tr),profile(q)
    u=F[:,[0,1,2,3]].copy();u[tr.km.isna().to_numpy(),1]=np.nan;u=(u-np.nanmean(u,axis=0))/np.maximum(.15,np.nanstd(u,axis=0));u=np.clip(u,-4,4)
    return X,V,P,Pq,u,np.c_[X,g*.6],np.c_[V,h*.6],np.c_[a,ca,xy,F],np.c_[b,cb,xq,Fq]
def main():
    t=time.time();d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv=next(GroupShuffleSplit(1,test_size=.2,random_state=1012026).split(d,groups=d.seller_id))
    tr,q=d.iloc[it],d.iloc[iv];assert not(set(tr.seller_id)&set(q.seller_id))
    np.savez_compressed(ROOT/'p101_work/groupaudit_split.npz',it=it,iv=iv)
    y=tr.discount.to_numpy();yy=q.discount.to_numpy();F,Fq=crossfit(tr,q);des=design(tr,q,F,Fq);X,V,P,Pq,u,A,B,AA,BB=des
    print('split',len(tr),len(q),'seller overlap',len(set(tr.seller_id)&set(q.seller_id)),flush=True)
    p0,_=gate(A,B,AA,BB,y,'log_0.12');z,_=gate(A,B,AA,BB,y,'hgb');p0=.65*p0+.35*z
    # raw-only baseline, same covariate features and field budget:
    Z,diag=fit_field2(X,V,y,tr,q,geom(tr,q),F,Fq,(4,.018,1.,True,False,'raw'),maxiter=1000)
    out={'separate_gate_field':median(np.column_stack([p0,p0[:,None]+(1-p0[:,None])*Z]))}
    print('baseline',diag,float(abs(yy-out['separate_gate_field']).mean()),flush=True)
    for name,conf in [('joint_gauss',(4,.018,0.,'gauss','raw',1.)),('joint_zone',(4,.018,0.,'mixed','raw',1.))]:
        p,z,di=jointfit(tr,q,des,conf,budget=1000);out[name]=median(np.column_stack([p,p[:,None]+(1-p[:,None])*z]));print(name,di,float(abs(yy-out[name]).mean()),flush=True)
    m=(q.seller_type.eq('dealer')&q.price_firm.eq(0)).to_numpy()
    res=pd.DataFrame(dict(idx=iv,id=q.id.to_numpy(),y=yy,dealer_flex=m,**out));res.to_csv(ROOT/'p101_work/groupaudit_predictions.csv',index=False)
    print('MAE',[(k,float(abs(yy-v).mean()),float(abs(yy[m]-v[m]).mean())) for k,v in out.items()],'seconds',time.time()-t)
if __name__=='__main__':main()
