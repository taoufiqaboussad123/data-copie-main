import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'deliverables/P93'))
import numpy as np,pandas as pd
from scipy import sparse
from scipy.special import expit
from sklearn.preprocessing import StandardScaler,OneHotEncoder,SplineTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from features import calc_economic
from specialist import spatial
from pit_transport import matrices
from calibration import GRID,median
from p92_advanced_spatial_hurdle import nonspatial
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
CUT=np.array([.4,.6,1,1.5,2.2,3,4,5,6,8,10,12,15,18,22,28,36,45])
def matrices2(tr,q):
    groups=tr.seller_id.to_numpy()
    E=np.zeros((len(tr),6));G=np.zeros((len(tr),24))
    for a,b in GroupKFold(4).split(tr,groups=groups):
        E[b]=calc_economic(tr.iloc[a],tr.iloc[b]);G[b]=spatial(tr.iloc[a],tr.iloc[b])
    eq=calc_economic(tr,q);gq=spatial(tr,q)
    def raw(d,e,g):
        a=nonspatial(d);a[:,9:11]=np.log1p(a[:,9:11])
        # seller activity scaled; price/kilometer already in logs
        a[:,5:7]=np.log1p(a[:,5:7])
        return np.column_stack([a,d.price_firm,d.seller_type.eq('dealer'),d.km.isna(),d.seats,d.doors,
                                (2019-d.reg_year)*d.km.isna(),e,g])
    A=raw(tr,E,G);B=raw(q,eq,gq)
    imp=SimpleImputer(strategy='median');A=imp.fit_transform(A);B=imp.transform(B)
    ss=StandardScaler().fit(A);a=np.clip(ss.transform(A),-5,5);b=np.clip(ss.transform(B),-5,5)
    core=[0,1,2,3,4,5,6,8,9,10,19,25,26,27,28,29,30]
    spl=SplineTransformer(n_knots=5,degree=2,extrapolation='constant',include_bias=False)
    sa=spl.fit_transform(a[:,core]);sb=spl.transform(b[:,core])
    def basis(x,orig,z):
        reg=orig[:,[20,21,22]]
        inter=np.einsum('ij,ik->ijk',reg,x[:,[0,1,2,3,4,8,9,19,25,26,27,28,29,30]]).reshape(len(x),-1)
        return np.column_stack([x,z,inter,.5*reg[:,[1]]*reg[:,[2]],.5*reg[:,[0]]*reg[:,[2]]])
    a0=basis(a,A,sa);b0=basis(b,B,sb)
    def cats(d):
        cc=d[['make','model','body_type','fuel','gearbox','origin','color','city','service_history']].fillna('_MISSING').astype(str).copy()
        cc['model_age']=cc.model+'|'+(d.reg_year//4).astype(str)
        cc['make_km']=cc.make+'|'+d.km.isna().astype(str)
        return cc
    enc=OneHotEncoder(handle_unknown='ignore',min_frequency=10)
    aa=sparse.hstack([sparse.csr_matrix(a0),enc.fit_transform(cats(tr))],format='csr')
    bb=sparse.hstack([sparse.csr_matrix(b0),enc.transform(cats(q))],format='csr')
    return aa,bb,a,b
def predict(tr,q):
    aa,bb,a,b=matrices2(tr,q);y=tr.discount.to_numpy();tail=y>.3
    ans={}
    def expand(x,z):
        l=np.log1p(CUT);k=len(l);xx=x[np.repeat(np.arange(x.shape[0]),k)];t=np.tile(l,len(z));c=(t-2)/1.2
        ss=np.repeat(z[:,[0,1,2,3,4,20,21,22,25,26,27,28,29,30]],k,axis=0)
        return sparse.hstack([xx,sparse.csr_matrix(np.column_stack([t,t*t/8,c[:,None]*ss*.6,
             np.maximum(c,0)[:,None]*ss*.4]))],format='csr')
    xx=expand(aa[tail],a[tail]);zz=expand(bb,b);lab=(y[tail,None]<=CUT).astype(int).ravel()
    for c in [.12,.5,1.5]:
        prob=[]
        for target in [y==0,y<=.3]:
            m=LogisticRegression(C=c,max_iter=350).fit(aa,target)
            prob.append(m.predict_proba(bb)[:,1])
        p0,low=prob[0],np.maximum(prob[0],prob[1])
        m=LogisticRegression(C=c,max_iter=350).fit(xx,lab,sample_weight=np.ones(len(lab))/len(CUT))
        F=np.maximum.accumulate(m.predict_proba(zz)[:,1].reshape(len(q),-1),axis=1)
        F=np.array([np.interp(GRID[2:],np.r_[.3,CUT],np.r_[0,row]) for row in F])
        full=np.column_stack([p0,low,low[:,None]+(1-low[:,None])*F])
        ans[f'direct{c}']=median(full)
    return ans
def run(j):
    seed,f=j;d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    with np.load(ROOT/f'artifacts/research/campagne_p83_quater_reprise/fold_{seed}_{f}.npz') as z:it,idx=z['train_idx'],z['idx'];assert np.array_equal(d.id.iloc[idx].to_numpy(str),z['id'])
    y=d.discount.to_numpy()[idx]
    ref=pd.read_csv(ROOT/f'p93_work/portable/oof_{seed}.csv').set_index('idx').loc[idx]
    pred={k:ref[k].to_numpy() for k in ['T4','P92','P93','P93_CDF']};pred.update(predict(d.iloc[it],d.iloc[idx]))
    pd.DataFrame(dict(idx=idx,y=y,fold=f,**pred)).to_csv(ROOT/f'p94_work/direct_{seed}_{f}.csv',index=False)
    print(seed,f,' '.join(f'{k}={np.abs(v-y).mean():.4f}' for k,v in pred.items()),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=5) as ex:list(ex.map(run,[(s,f) for s in [84471613,84471614] for f in range(1,6)]))
