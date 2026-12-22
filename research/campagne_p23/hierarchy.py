"""Fold-local hierarchical valuation and uncertainty proxies for P23."""
from collections import defaultdict
import time
import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from research.campagne_01 import validation as val

def design(d):
    z=val.normalized(d,'deux'); out=[]
    for r in z.itertuples():
        make=str(r.make); model=make+'|'+str(r.model); fuel=str(r.fuel)
        yr=float(r.reg_year); t=(yr-2010)/5; motor=np.log(max(float(r.engine_l),.1))
        a={'year':t,'year2':t*t,'motor':motor,'fiscal':float(r.fiscal_power)/10,
           'make='+make:1.,'model='+model:.7,'fuel='+fuel:1.,'year_cat='+str(int(yr)):.6,
           'make_slope='+make:.7*t,'model_slope='+model:.4*t,
           'motor_make='+make:.6*motor,'motor_model='+model:.4*motor,
           'model_fuel='+model+'|'+fuel:.6,'motor_fuel='+fuel:.5*motor,
           'model_year='+model+'|'+str(int(yr)):.3}
        for knot in (2000,2005,2010,2015):
            h=max(0.,(yr-knot)/5)
            a['hinge_'+str(knot)]=h
            a['make_hinge_'+str(knot)+'='+make]=.45*h
            a['model_hinge_'+str(knot)+'='+model]=.25*h
        if pd.isna(r.km):
            a['km_missing']=1.; a['km_missing_year']=t
        else:
            rel=max(0.,float(r.km))/max(1.,2018.-yr)
            k=np.log1p(rel)/4-2
            a.update(km_rel=k,km_rel2=k*k,km_year=k*t)
            a['km_fuel='+fuel]=.6*k; a['km_model='+model]=.3*k
        for c in ('body_type','gearbox','origin','service_history','first_owner'):
            a[c+'='+str(getattr(r,c))]=.7
        out.append(a)
    return out

def targets(d):
    p=val.normalized(d,'deux').price_mad.to_numpy(float)
    return np.column_stack([np.log(p),-np.log1p(-d.discount.to_numpy(float)/100)])

def fit_predict(rows, y, query):
    enc=DictVectorizer(); a=enc.fit_transform(rows); b=enc.transform(query)
    model=Ridge(alpha=1.5,solver='lsqr',tol=1e-6).fit(a,y)
    return model.predict(b)

def keys(d):
    make=d.make.astype(str); model=make+'|'+d.model.astype(str)
    year=(d.reg_year//3*3).astype(str); fuel=d.fuel.astype(str)
    return [make.to_numpy(),model.to_numpy(),(model+'|'+year+'|'+fuel).to_numpy()]

def variance_map(d, squared, query):
    prior=float(np.mean(squared)); result=np.full(len(query),prior)
    for kt,kq in zip(keys(d),keys(query)):
        tab=pd.DataFrame({'k':kt,'v':squared}).groupby('k').v.agg(['sum','count'])
        sums=pd.Series(kq).map(tab['sum']).to_numpy(float)
        counts=pd.Series(kq).map(tab['count']).to_numpy(float)
        ok=np.isfinite(counts)
        result[ok]=(sums[ok]+25*result[ok])/(counts[ok]+25)
    return np.maximum(result,1e-8)

def comparables(d,q):
    z=val.normalized(d,'deux'); w=val.normalized(q,'deux')
    groups=defaultdict(list)
    for i,k in enumerate(zip(z.make,z.model)): groups[k].append(i)
    yr=z.reg_year.to_numpy(float); eng=z.engine_l.to_numpy(float); km=z.km.to_numpy(float); fuel=z.fuel.to_numpy()
    yrq=w.reg_year.to_numpy(float); eq=w.engine_l.to_numpy(float); kq=w.km.to_numpy(float); fq=w.fuel.to_numpy()
    count=np.zeros(len(q)); neff=np.zeros(len(q)); dist=np.full(len(q),10.)
    for j,key in enumerate(zip(w.make,w.model)):
        ix=np.asarray(groups.get(key,[]),dtype=int)
        if not len(ix): continue
        both=np.isfinite(km[ix]) & np.isfinite(kq[j])
        kd=np.ones(len(ix)); kd[both]=abs(np.log1p(km[ix][both])-np.log1p(kq[j]))
        ed=abs(np.log(np.maximum(eng[ix],.1)/max(eq[j],.1)))
        yd=abs(yr[ix]-yrq[j]); fd=(fuel[ix]!=fq[j]).astype(float)
        dd=yd/3+ed/.35+kd+2*fd
        strict=(yd<=2)&(ed<=np.log(1.25))&(fd==0)&((~both)|(kd<=np.log(2)))
        count[j]=strict.sum(); dist[j]=float(dd.min())
        weights=np.exp(-dd[strict]); neff[j]=weights.sum()**2/(np.square(weights).sum()+1e-12) if len(weights) else 0.
    return count,neff,dist

def one_subfit(d, q, seed, deadline):
    """Fit on d only. Return valuation, residual scale, instability and support for q."""
    rows=design(d); query=design(q); y=targets(d); n=len(d)
    main=fit_predict(rows,y,query)
    oof=np.full((n,3),np.nan); query_nets=[]
    for rep in range(3):
        for ia,ib in KFold(3,shuffle=True,random_state=seed+rep).split(d):
            if time.perf_counter()>deadline: raise TimeoutError('P23 budget exhausted')
            train=[rows[i] for i in ia]; held=[rows[i] for i in ib]
            pred=fit_predict(train,y[ia],held+query)
            oof[ib,rep]=pred[:len(ib),0]-pred[:len(ib),1]
            query_nets.append(pred[len(ib):,0]-pred[len(ib):,1])
    assert np.isfinite(oof).all()
    net=y[:,0]-y[:,1]; err=net-oof.mean(1)
    # Robust residual variance minus a proxy for variance of the OOF mean.
    sq=err**2; cap=float(np.quantile(sq,.95)); sq=np.minimum(sq,cap)
    natural=np.maximum(sq-np.var(oof,axis=1,ddof=1)/3,0.)
    natural_q=variance_map(d,natural,q)
    model_var=np.var(np.asarray(query_nets),axis=0,ddof=1)
    count,neff,dist=comparables(d,q)
    price=np.log(val.normalized(q,'deux').price_mad.to_numpy(float))
    aa=price-main[:,0]; bb=main[:,1]
    dp=np.log(val.normalized(d,'deux').price_mad.to_numpy(float))
    gap_oof=dp-oof.mean(1)
    prior=float(np.mean(gap_oof)); signal=max(float(np.var(gap_oof)),1e-8)
    reliability=signal/(signal+model_var+natural_q/(1+neff))
    adjusted=prior+reliability*(aa+bb-prior)
    return np.column_stack([aa,bb,np.sqrt(natural_q),np.sqrt(model_var),count,neff,dist,reliability,adjusted-aa])

def crossfit(d,q,seed,n_splits,deadline):
    """Training rows get only subfits excluding their targets; query averages subfits."""
    oof=np.full((len(d),9),np.nan); query=[]
    for j,(ia,ib) in enumerate(KFold(n_splits,shuffle=True,random_state=seed).split(d)):
        held=d.iloc[ib].copy(); held['discount']=np.nan
        both=pd.concat([held,q],ignore_index=True)
        pred=one_subfit(d.iloc[ia].reset_index(drop=True),both,seed+100*(j+1),deadline)
        oof[ib]=pred[:len(ib)]; query.append(pred[len(ib):])
    assert np.isfinite(oof).all()
    return oof,np.mean(query,axis=0)
