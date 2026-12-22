"""Second-stage predictability audit using only within-original-holdout labels."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import importlib.util,sys,json
R=Path(__file__).resolve().parents[1];D=R/'p145_work';O=R/'deliverables/P145'
spec=importlib.util.spec_from_file_location('core',R/'p114_work/run.py');core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
import numpy as np,pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from scipy.optimize import minimize
from concurrent.futures import ProcessPoolExecutor
NAMES=['listing','time','mechanical','price_precision','categories','missingness','geo']
def blocks(d,o):
    x=d.price_mad.to_numpy(float);price=np.where(x<1000,x*1000,x);lp=np.log(np.maximum(price,1.));km=d.km.to_numpy(float);age=2019-d.reg_year.to_numpy(float)
    opt=d.filter(regex='^opt_').to_numpy(float);e=np.where(d.engine_l>10,d.engine_l/1000,d.engine_l);anchor=o.P103T_P104.to_numpy();pred=o[['P100','P102_plus','P103','P103T']].to_numpy()
    base=np.c_[np.log1p(anchor),d.price_firm,d.seller_type.eq('dealer'),d.km.isna(),(pred-anchor[:,None])/(1+anchor[:,None]),(pred.max(1)-pred.min(1))/(1+anchor)]
    cats=d[['make','model','fuel','gearbox','body_type','color','origin','service_history']].fillna('NA').astype(str).copy();cats['model']=cats.make+'|'+cats.model
    listing=np.c_[d.n_photos,np.log1p(d.desc_length),d.title_length,d.phone_verified,np.log1p(d.seller_n_ads),d.seller_since_months,d.first_owner,d.title_length-(d.make.str.len()+d.model.str.len()),d.version.fillna('').str.len()]
    temporal=np.c_[d.post_month,np.sin(2*np.pi*d.post_month/12),np.cos(2*np.pi*d.post_month/12),d.ad_hour,np.sin(2*np.pi*d.ad_hour/24),np.cos(2*np.pi*d.ad_hour/24),d.ad_weekday,np.sin(2*np.pi*d.ad_weekday/7),np.cos(2*np.pi*d.ad_weekday/7)]
    mech=np.c_[age,np.log1p(km),np.log1p(km/np.maximum(age,1)),lp,e,d.fiscal_power,d.seats,d.doors,opt.sum(1),opt,d.service_history.eq('oui'),d.service_history.eq('non')]
    def rounding(v):
        return np.column_stack([np.isclose(np.mod(v,k),0) for k in [1000,5000,10000]]).astype(float)
    prec=np.c_[lp,x<1000,rounding(price),rounding(km)]
    miss=d[['km','version','color','body_type','fuel','gearbox','seats','doors','engine_l','fiscal_power','service_history']].isna().to_numpy(float)
    miss=np.c_[miss,miss.sum(1)]
    geo=np.c_[d.lat,d.lon]
    return base,dict(listing=listing,time=temporal,mechanical=mech,price_precision=prec,categories=cats,missingness=miss,geo=geo)
def enc(arr,a,b):
    if isinstance(arr,pd.DataFrame):
        o=OneHotEncoder(min_frequency=10,max_categories=50,handle_unknown='infrequent_if_exist',sparse_output=False)
        return .75*o.fit_transform(arr.iloc[a]),.75*o.transform(arr.iloc[b])
    p=SimpleImputer(strategy='median',keep_empty_features=True,add_indicator=True);x=p.fit_transform(arr[a]);z=p.transform(arr[b]);s=StandardScaler().fit(x);x=np.clip(s.transform(x),-4,4);z=np.clip(s.transform(z),-4,4)
    return np.c_[x,.5*np.maximum(x,0),.5*np.minimum(x,0)],np.c_[z,.5*np.maximum(z,0),.5*np.minimum(z,0)]
def geof(d,a,b):
    t=d.iloc[a];q=d.iloc[b];cities=sorted(t.city.unique());x=[];z=[]
    for c in cities:
        i=t.city.eq(c).to_numpy();j=q.city.eq(c).to_numpy();mu=t.loc[i,['lat','lon']].to_numpy().mean(0);sd=np.maximum(t.loc[i,['lat','lon']].to_numpy().std(0),.001)
        A=np.clip((t[['lat','lon']].to_numpy()-mu)/sd,-4,4);B=np.clip((q[['lat','lon']].to_numpy()-mu)/sd,-4,4)
        def fun(v,m):return np.c_[m,v*m[:,None],(v*v).sum(1)*m,np.exp(-(v*v).sum(1)/2)*m,v[:,0]*v[:,1]*m]
        x.append(fun(A,i));z.append(fun(B,j))
    return .6*np.column_stack(x),.6*np.column_stack(z)
def lad(A,B,p,q,y,d,e):
    regime=np.c_[d.price_firm,d.seller_type.eq('dealer'),d.km.isna()].astype(float)-.5
    rr=np.c_[e.price_firm,e.seller_type.eq('dealer'),e.km.isna()].astype(float)-.5
    a=np.c_[np.ones(len(A)),A,regime,.35*np.einsum('ij,ik->ijk',A,regime).reshape(len(A),-1)];b=np.c_[np.ones(len(B)),B,rr,.35*np.einsum('ij,ik->ijk',B,rr).reshape(len(B),-1)]
    s=np.maximum(1.,1+p);sq=np.maximum(1.,1+q);w=s/s.sum();y=(y-p)/s
    pen=np.full(a.shape[1],.07);pen[0]=.025
    def fun(v):
        z=y-a@v;h=np.sqrt(z*z+.08**2)
        return float(w@h+pen@(v*v)),-a.T@(w*z/h)+2*pen*v
    r=minimize(fun,np.zeros(a.shape[1]),method='L-BFGS-B',jac=True,options={'maxiter':180,'ftol':1e-9})
    return np.maximum(0,q+np.clip(sq*(b@r.x),-2.5,2.5))
def job(job):
    seed,fold=job;all_=pd.read_csv(R/f'deliverables/P104/oof_P104_{seed}.csv');o=all_[all_.fold.eq(fold)].reset_index(drop=True).copy();d=core.d.iloc[o.idx.to_numpy()].reset_index(drop=True);assert np.array_equal(d.id,o.id) and np.allclose(d.discount,o.y)
    o['seed']=seed;o['seller_id']=d.seller_id.to_numpy();o['missing_flex']=(d.km.isna()&d.price_firm.eq(0)).to_numpy();o['known_flex']=(d.km.notna()&d.price_firm.eq(0)).to_numpy()
    p=o.P103T_P104.to_numpy();y=o.y.to_numpy();base,raw=blocks(d,o);preds={k:np.full(len(o),np.nan) for k in ['context',*NAMES,'all']}
    registry=[]
    for a,b in GroupKFold(3,shuffle=True,random_state=14500+fold).split(d,groups=d.seller_id):
        assert not set(d.iloc[a].seller_id)&set(d.iloc[b].seller_id)
        A,B=enc(base,a,b);extras={}
        for k in NAMES:extras[k]=geof(d,a,b) if k=='geo' else enc(raw[k],a,b)
        for key in preds:
            if key=='context':X,V=A,B
            elif key=='all':X,V=np.c_[A,*[extras[k][0] for k in NAMES]],np.c_[B,*[extras[k][1] for k in NAMES]]
            else:X,V=np.c_[A,extras[key][0]],np.c_[B,extras[key][1]]
            preds[key][b]=lad(X,V,p[a],p[b],y[a],d.iloc[a],d.iloc[b])
        registry.append(dict(train_idx=o.idx.to_numpy()[a].tolist(),valid_idx=o.idx.to_numpy()[b].tolist()))
    for k,v in preds.items():assert np.isfinite(v).all();o['diagnostic_'+k]=v
    o.to_csv(D/f'hist_{seed}_{fold}.csv',index=False);(D/f'registry_{seed}_{fold}.json').write_text(json.dumps(registry))
    print(seed,fold,{k:float(abs(y-v).mean()) for k,v in preds.items()},flush=True);return o
if __name__=='__main__':
    jobs=[(s,f) for s in core.SEEDS for f in range(1,6)]
    with ProcessPoolExecutor(max_workers=4) as ex:o=pd.concat(list(ex.map(job,jobs)),ignore_index=True)
    o.to_csv(O/'P145_OOF.csv',index=False);rows=[]
    for scope,z in [('pooled',o),('missing_flex',o[o.missing_flex]),('known_flex',o[o.known_flex]),('firm',o[~o.known_flex&~o.missing_flex]),*[(str(k),v) for k,v in o.groupby('seed')]]:
        for k in ['context',*NAMES,'all']:
            c='diagnostic_'+k
            for base in ['P103T_P104']+(['diagnostic_context'] if k!='context' else []):
                g=abs(z.y-z[base])-abs(z.y-z[c]);lo,hi=core.ci(z,g)
                rows.append(dict(scope=scope,model=c,control=base,n=len(z),n_unique=z.idx.nunique(),mae=abs(z.y-z[c]).mean(),control_mae=abs(z.y-z[base]).mean(),gain=g.mean(),ci_lo=lo,ci_hi=hi))
    a=pd.DataFrame(rows);a.to_csv(O/'P145_RESULTS.csv',index=False);print(a[a.scope.isin(['pooled','missing_flex','known_flex'])].to_string(index=False))
