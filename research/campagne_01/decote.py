"""Contrôle complémentaire avec partage linéaire des effets de modèle et d'année."""
from .temoin import compare
from .distribution import inner_splits
from .validation import T, Y, D, normalized, pd, np, clock, save, sys, partitions
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge

def design(raw):
    t=normalized(raw,'deux')
    rows=[]
    for x in t.itertuples():
        row={}
        for col in ['make','reg_year','fuel','body_type','gearbox','doors','seats','origin','service_history','first_owner']:
            row[col+'='+str(getattr(x,col))]=1.
        model=x.make+'|'+x.model
        row['model='+model]=1.
        row['model_fuel='+model+'|'+str(x.fuel)]=.55
        row['model_body='+model+'|'+str(x.body_type)]=.55
        row['year_make='+str(x.reg_year)+'|'+x.make]=.45
        # Origine arbitraire de centrage, sans information sur la date de mise en vente.
        year=(x.reg_year-2010)/5
        row['year']=year
        row['year2']=year**2
        row['slope_make='+x.make]=year*.7
        row['slope_model='+model]=year*.45
        row['motor']=np.log(x.engine_l)
        row['fiscal']=x.fiscal_power/10
        row['motor_year']=row['motor']*year
        row['motor_make='+x.make]=row['motor']*.7
        row['motor_model='+model]=row['motor']*.6
        if pd.isna(x.km):
            row['missing']=1.
            row['miss_year']=year
        else:
            km=x.km/100000
            row['km']=km
            row['km_year']=km*year
            row['km2']=km*km
            row['logkm']=np.log1p(km*10)
            row['km_fuel='+str(x.fuel)]=km*.5
            row['km0']=float(km==0)
        rows.append(row)
    return rows

def ridge(tr,va,seed,grp,n,*,affiche):
    z,w=normalized(tr,'deux'),normalized(va,'deux')
    x,b=design(tr),design(va)
    px=z.price_mad.to_numpy()
    y=np.log(px if affiche else px*(1-z.discount.to_numpy()/100))
    oo=np.full(len(tr),np.nan)
    ext=[]
    for ia,ib in inner_splits(tr,seed,grp,n):
        enc=DictVectorizer()
        a=enc.fit_transform([x[k] for k in ia])
        hold=enc.transform([x[k] for k in ib]+b)
        model=Ridge(alpha=1.5,solver='lsqr',tol=1e-6).fit(a,y[ia])
        pred=model.predict(hold)
        oo[ib]=pred[:len(ib)]
        ext.append(pred[len(ib):])
    est=np.mean(ext,axis=0)
    assert np.isfinite(oo).all()
    return np.log(px)-oo,np.log(w.price_mad.to_numpy())-est,np.exp(est)

arms=('decote_affiche','decote_net')
if __name__=='__main__':
    for p in sys.argv[1:]:
        for fold,(i,v) in enumerate(partitions(p),1):
            path=D/f'decote_{p}_{fold}.npz'
            if path.exists(): continue
            start=clock()
            r=compare(p,fold,i,v,ridge,arms)
            r['elapsed']=clock()-start
            save(path,**r)
            print(p,fold,r['elapsed'],{k:np.abs(Y[v]-r[k]).mean() for k in arms},flush=True)
