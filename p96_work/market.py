"""Nonlinear and text-assisted reference value distributions, inner reference only."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'deliverables/P95'));sys.path.insert(0,str(ROOT/'p95_work'))
import numpy as np,pandas as pd
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingRegressor,HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from features import economic_design
from concurrent.futures import ProcessPoolExecutor

def normalize(d):return np.log(np.where(d.price_mad<1000,d.price_mad*1000,d.price_mad))

def matrix(tr,q):
    def raw(d):
        age=2019-d.reg_year.to_numpy(float);km=d.km.to_numpy(float)
        v=d.version.fillna('').astype(str)
        e=np.where(d.engine_l>10,d.engine_l/1000,d.engine_l)
        opt=d[[c for c in d if c.startswith('opt_')]].to_numpy(float)
        hp=pd.to_numeric(v.str.extract(r'(?i)(\d{2,3})\s*(?:bhp|hp|ch|cv)\b')[0],errors='coerce')
        volts=pd.to_numeric(v.str.extract(r'(?i)(\d\.\d{1,2})')[0],errors='coerce')
        vv=np.column_stack([hp,volts,v.str.len(),v.eq(''),v.str.contains('(?i)turbo|tdi|dci|bluehdi|ecoboost'),
                 v.str.contains('(?i)hybrid|electric'),v.str.contains('(?i)4matic|quattro|4x4|xdrive'),v.str.contains('(?i)sport|amg|premium|luxury|titanium'),
                 v.str.contains('(?i)auto|dsg|tronic|powershift|pdk'),v.str.contains('(?i)se\b|zetec|allure|active|comfort|trend')])
        return np.column_stack([age,np.log1p(km),np.isnan(km),np.log1p(km/np.maximum(age,1)),e,d.fiscal_power,d.seats,d.doors,
                 d.first_owner,d.price_firm,d.seller_type.eq('dealer'),d.service_history.eq('oui'),d.service_history.eq('non'),
                 d.n_photos,np.log1p(d.desc_length),np.log1p(d.title_length),d.phone_verified,
                 np.log1p(d.seller_n_ads),np.log1p(d.seller_since_months),d.post_month,opt,opt.sum(1),vv])
    A,B=raw(tr),raw(q);n=A.shape[1]
    cats=['make','model','version','body_type','gearbox','fuel','origin','city','color','service_history']
    for c in cats:
        v=tr[c].fillna('MISSING').astype(str);counts=v.value_counts();labels=counts[counts>=3].index[:200];enc={j:i for i,j in enumerate(labels)}
        def encode(d):return d[c].fillna('MISSING').astype(str).map(enc).fillna(len(enc)).to_numpy(float)
        A=np.column_stack([A,encode(tr)]);B=np.column_stack([B,encode(q)])
    return A,B,[False]*n+[True]*len(cats)

def market(tr,q):
    q=q.copy();q['discount']=np.nan
    A,B,cat=matrix(tr,q);lp=normalize(tr);qp=normalize(q);y=tr.discount.to_numpy(float);net=lp+np.log1p(-y/100)
    qs=[];ans=[]
    for z in [lp,net]:
        pred=[]
        for tau in [.15,.5,.85]:
            m=HistGradientBoostingRegressor(loss='quantile',quantile=tau,max_iter=130,max_leaf_nodes=19,min_samples_leaf=22,
                   l2_regularization=9,learning_rate=.065,categorical_features=cat,random_state=96)
            m.fit(A,z);pred.append(m.predict(B))
        v=np.sort(np.column_stack(pred),axis=1);qs.append(v)
        wid=np.maximum(v[:,2]-v[:,0],.1)
        ans.extend([qp-v[:,1],(qp-v[:,1])/wid,wid,qp-v[:,0],qp-v[:,2]])
    v1,v2=qs
    ans.extend([v1[:,1]-v2[:,1],100*(1-np.exp(np.clip(v2[:,1]-qp,-1,1))),v1[:,1],v2[:,1]])
    # Text-assisted price reference, hybrid char ngram + economic one-hot design.
    a,b=economic_design(tr,q)
    va=(tr.make.fillna('')+' '+tr.model.fillna('')+' '+tr.version.fillna('')).astype(str)
    vb=(q.make.fillna('')+' '+q.model.fillna('')+' '+q.version.fillna('')).astype(str)
    vec=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=2,max_features=15000,sublinear_tf=True)
    a=sparse.hstack([a,4*vec.fit_transform(va)],format='csr');b=sparse.hstack([b,4*vec.transform(vb)],format='csr')
    r1=Ridge(alpha=8.,solver='lsqr').fit(a,lp).predict(b);r2=Ridge(alpha=8.,solver='lsqr').fit(a,net).predict(b)
    ans.extend([qp-r1,qp-r2,r1-r2])
    # Mileage proxy and missingness propensity, without using discount.
    # The first four raw features contain mileage and must be removed.
    U=np.column_stack([A[:,[0]],A[:,4:],lp]);V=np.column_stack([B[:,[0]],B[:,4:],qp]);cc=[False]+cat[4:]+[False]
    obs=tr.km.notna().to_numpy();zk=np.log1p(tr.km.to_numpy(float)[obs]);kk=[]
    for tau in [.2,.5,.8]:
        m=HistGradientBoostingRegressor(loss='quantile',quantile=tau,max_iter=100,max_leaf_nodes=15,min_samples_leaf=25,
             l2_regularization=10,learning_rate=.065,categorical_features=cc,random_state=96).fit(U[obs],zk)
        kk.append(m.predict(V))
    kk=np.sort(np.column_stack(kk),axis=1)
    ans.extend([kk[:,1],kk[:,2]-kk[:,0],np.log1p(q.km.to_numpy())-kk[:,1]])
    m=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=13,min_samples_leaf=30,l2_regularization=10,
          learning_rate=.06,categorical_features=cc,random_state=96).fit(U,~obs)
    ans.append(m.predict_proba(V)[:,1])
    return np.column_stack(ans)

def jobs(s,f,d):
    ret=[];z=np.load(ROOT/f'artifacts/research/campagne_p83_quater_reprise/fold_{s}_{f}.npz');it,iv=z['train_idx'],z['idx']
    for k,(a,b) in enumerate(GroupKFold(4).split(it,groups=d.seller_id.iloc[it])):
        ret.append((s,f,k,it[a],it[b]))
    ret.append((s,f,4,it,iv));return ret
def piece(j):
    s,f,k,it,iv=j;d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    path=ROOT/f'p96_work/market_{s}_{f}_{k}.npz'
    if not path.exists():
        M=market(d.iloc[it],d.iloc[iv])
        np.savez_compressed(path,it=it,iv=iv,M=M)
        print('market',s,f,k,flush=True)
    return s,f,k
if __name__=='__main__':
    d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    jj=[j for s in [84471613,84471614] for f in range(1,6) for j in jobs(s,f,d)]
    with ProcessPoolExecutor(max_workers=8) as ex:list(ex.map(piece,jj))
