"""P93 feature generation, using exclusively each outer training fold."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'deliverables'))
import p92_advanced_spatial_hurdle as old
import numpy as np,pandas as pd
from scipy import sparse
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.ensemble import HistGradientBoostingRegressor
from scipy.special import ndtri
from scipy.spatial.distance import cdist

D=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
def economic_design(tr,q):
    def convert(d):
        x=pd.DataFrame()
        x['age']=2020-d.reg_year
        age=x.age.to_numpy(float)
        x['age2']=age**2/100
        for cut in [5,10,15]:x['age_h'+str(cut)]=np.maximum(age-cut,0)
        x['km']=np.log1p(d.km)
        x['km_na']=d.km.isna().astype(float)
        x['km_age']=x.km/(age+1)
        x['engine']=np.log1p(np.where(d.engine_l>10,d.engine_l/1000,d.engine_l))
        x['fiscal']=d.fiscal_power
        for col in ['seats','doors','first_owner']:x[col]=d[col]
        for col in [c for c in d if c.startswith('opt_')]:x[col]=d[col]
        # Market value is regressed without recorded asking price or discount as features.
        cats=d[['make','model','version','gearbox','fuel','body_type','origin','service_history','city','seller_type']].fillna('_MISSING').astype(str).copy()
        cats['model']=cats.make+'|'+cats.model
        cats['make_age']=cats.make+'|'+(d.reg_year//4).astype(str)
        cats['model_age']=cats.model+'|'+(d.reg_year//4).astype(str)
        cats['model_gear']=cats.model+'|'+cats.gearbox
        cats['model_fuel']=cats.model+'|'+cats.fuel
        return x.to_numpy(float),cats
    a,b=convert(tr);c,d=convert(q)
    imp=SimpleImputer(strategy='median',add_indicator=True)
    sc=StandardScaler()
    a=sc.fit_transform(imp.fit_transform(a));c=sc.transform(imp.transform(c))
    enc=OneHotEncoder(handle_unknown='ignore',min_frequency=2,dtype=float)
    return sparse.hstack([sparse.csr_matrix(a),enc.fit_transform(b)],format='csr'),sparse.hstack([sparse.csr_matrix(c),enc.transform(d)],format='csr')
def calc_economic(tr,q):
    lp=lambda d:np.log(np.where(d.price_mad<1000,d.price_mad*1000,d.price_mad))
    y=tr.discount.to_numpy(float);price=lp(tr);qp=lp(q)
    a,b=economic_design(tr,q)
    out=[]
    for al in [3.,20.]:
        rp=Ridge(alpha=al,solver='lsqr').fit(a,price).predict(b)
        rn=Ridge(alpha=al,solver='lsqr').fit(a,price+np.log1p(-y/100)).predict(b)
        out.extend([qp-rp,qp-rn,rp-rn])
    return np.column_stack(out)

def local_tail(tr,q,pit):
    """Multi-scale tail and PIT features from external training rows only.
       Use centered price and year to distinguish tail quality from composition.
    """
    out=[]
    y=tr.discount.to_numpy(float);tp=ndtri(np.clip(pit,.005,.995))
    city=tr.city.to_numpy(); qc=q.city.to_numpy()
    sellers=tr.seller_id.to_numpy();qs=q.seller_id.to_numpy()
    priv=tr.seller_type.eq('private').to_numpy();flex=tr.price_firm.eq(0).to_numpy()
    xy=tr[['lat','lon']].to_numpy(); qxy=q[['lat','lon']].to_numpy()
    # Crude four-fold OOF rating of tail only. No coordinates in base.
    it=np.flatnonzero(priv&flex&(y>.3))
    hat=np.zeros(len(it)); tar=np.log1p(y[it])
    xx=old.nonspatial(tr)
    for a,b in KFold(4,shuffle=True,random_state=93).split(it):
        m=HistGradientBoostingRegressor(loss='squared_error',max_iter=80,max_leaf_nodes=9,min_samples_leaf=25,l2_regularization=8,learning_rate=.06).fit(xx[it[a]],tar[a])
        hat[b]=m.predict(xx[it[b]])
    tailres=np.zeros(len(y));tailres[it]=tar-hat
    res=np.zeros((len(q),8))
    for c in np.unique(qc):
        a=np.flatnonzero((city==c)&priv&flex);b=np.flatnonzero(qc==c)
        assert not(set(sellers[a])&set(qs[b]))
        dist=cdist(qxy[b],xy[a])
        for i,(sigma,target,mask) in enumerate([
            (.007,(y[a]<=.3).astype(float),np.ones(len(a),bool)),
            (.007,tp[a],np.ones(len(a),bool)),
            (.007,tailres[a],y[a]>.3),
            (.018,tailres[a],y[a]>.3),
            (.008,(tp[a]<0).astype(float),np.ones(len(a),bool)),
            (.018,(tp[a]<0).astype(float),np.ones(len(a),bool)),
            (.008,(y[a]>10).astype(float),np.ones(len(a),bool)),
            (.018,(y[a]>10).astype(float),np.ones(len(a),bool))]):
            w=np.exp(-.5*(dist[:,mask]/sigma)**2)
            prior=np.mean(target[mask]) if np.any(mask) else 0
            res[b,i]=(w@target[mask]+3*prior)/(w.sum(1)+3)
    return res

def build(tr,q,p,t3,s11,local,pit):
    geo=pd.concat([old.spatial_features(tr,q,pit),old.advanced_fields(tr,q,pit)],axis=1)
    X,S=old.features(q,p,t3,s11,local,geo)
    econ=calc_economic(tr,q)
    tail=local_tail(tr,q,pit)
    extra=old.nonspatial(q)
    # No IDs; fixed feature order.
    return X,S,econ,tail,extra

if __name__=='__main__':
    for seed in old.SEEDS:
        for f in range(1,6):
            dest=ROOT/f'p93_work/feature_{seed}_{f}.npz'
            if dest.exists():continue
            z=np.load(ROOT/f'artifacts/research/campagne_p83_quater_reprise/fold_{seed}_{f}.npz',allow_pickle=False)
            it,iv=z['train_idx'],z['idx']
            assert np.array_equal(D.id.iloc[iv].to_numpy(str),z['id'])
            X,S,E,L,V=build(D.iloc[it],D.iloc[iv],z['T4'],z['T3'],z['S11'],z['local_level'],z['pit_train'])
            np.savez_compressed(dest,X=X,S=S,E=E,L=L,V=V,p=z['T4'],idx=iv,id=z['id'])
            print(seed,f,'complete',flush=True)
