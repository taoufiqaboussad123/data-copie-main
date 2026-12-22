"""Raw-only seller-disjoint feature ablation, same P101 audit split.
Not an independent sample from historical research, not a comparison to P100.
"""
import os,sys,time
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for x in ['p99_work','p100_work','p101_work']:sys.path.insert(0,str(ROOT/x))
from structural import *
from calibration import from_quant,TAUS,median
from fingerprint import crossfit
def main():
    d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    a=np.load(ROOT/'p101_work/groupaudit_split.npz');tr=d.iloc[a['it']].reset_index(drop=True);q=d.iloc[a['iv']].reset_index(drop=True)
    assert not set(tr.seller_id)&set(q.seller_id)
    R,S,ca,cb=raw_design(tr,q);_,_,ga,gb,geo,geoq=geo_basis(tr,q)
    X=np.c_[R,ca,geo,ga];V=np.c_[S,cb,geoq,gb]
    F,Fq=crossfit(tr,q);out={};y=tr.discount.to_numpy();t=time.time()
    for name,A,B in [('raw',X,V),('raw_plus_fingerprint',np.c_[X,F],np.c_[V,Fq])]:
        # Identical fixed model and hyperparameters, only added features differ.
        gate=[]
        for yy in [y==0,y<=.3]:
            m=HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=15,min_samples_leaf=30,l2_regularization=10,learning_rate=.065,random_state=102).fit(A,yy)
            gate.append(m.predict_proba(B)[:,1])
        z=[]
        for tau in TAUS:
            i=y>.3;m=HistGradientBoostingRegressor(loss='quantile',quantile=tau,max_iter=110,max_leaf_nodes=13,min_samples_leaf=25,l2_regularization=10,learning_rate=.065,random_state=102).fit(A[i],y[i])
            z.append(m.predict(B))
        out[name]=median(from_quant(gate[0],np.maximum(*gate),np.sort(np.column_stack(z),axis=1),45.))
        print(name,abs(q.discount-out[name]).mean(),'seconds',time.time()-t,flush=True)
    out['raw_pool']=.75*out['raw']+.25*out['raw_plus_fingerprint']
    result=pd.DataFrame({'idx':a['iv'],'id':q.id,'y':q.discount,**out})
    result.to_csv(ROOT/'p102_work/groupcheck_predictions.csv',index=False)
    print('group split',len(tr),len(q),'overlap',0,[(k,float(abs(q.discount-v).mean())) for k,v in out.items()],flush=True)
if __name__=='__main__':main()
