"""P104 selected guarded routing. Three disjoint segments, conservative 50%
weights for newly learned risk gates, carry-over forest in untouched segment.
Choice exploratory on reused historical OOF. No Kaggle action.
"""
import os,sys,json,hashlib
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
from evaluate import load,masks,metrics,boot,SEEDS,d
for p in ['p99_work','p100_work','p101_work','p102_work','p103_work']:sys.path.insert(0,str(ROOT/p))
from p99_replay import test_arrays
from anchorcal import ref_proxy
from fingerprint import crossfit
from market_graph import graph
from anchor_align import proxy
from risk_gate import experts
import numpy as np,pandas as pd
OUT=ROOT/'deliverables/P104'
RULES=[('private_miss','forest',1.),('old_known','ridge150_0.08',.5),('dealer_miss','tree3_0.16',.5)]
def route(q,base,ex,rules=RULES):
    m=masks(q);p=np.asarray(base).copy();w=np.zeros(len(q))
    for seg,k,t in rules:
        p+=t*m[seg]*(np.asarray(ex[k])-base);w+=t*m[seg]
    assert (w<=1).all() and np.isfinite(p).all()
    return np.maximum(0,p)
def oof():
    x=load();ex={'forest':x['P103_forest::relative_cdf5_risk_0.0'],'ridge150_0.08':x['risk::ridge150_0.08'],'tree3_0.16':x['risk::tree3_0.16']}
    result={};rows=[]
    for base in ['P103','P103T']:
        for name,rules in [('selected',RULES),('aggressive',RULES[:2]+[('dealer_miss','tree3_0.16',1.)])]:
            p=route(d.iloc[x.idx],x[base],ex,rules);score=metrics(x,p,base)
            temp=dict(mae=score[0],gain=score[1],wins=score[2],seed_gains=score[3:],bootstrap_95=boot(x,p,base),rules=rules)
            result[base+'_'+name]=temp
            if name=='selected':
                x[base+'_P104']=p
                for seg,m in masks(d.iloc[x.idx]).items():
                    if seg not in ['global','private_miss','old_known','dealer_miss']:continue
                    rows.append([base,seg,int(m.sum()/2),float(abs(x.y[m]-x[base][m]).mean()),float(abs(x.y[m]-p[m]).mean())])
    for s in SEEDS:
        x.loc[x.seed==s,['idx','id','fold','y','P100','P102_plus','P103','P103T','P103_P104','P103T_P104']].to_csv(OUT/f'oof_P104_{s}.csv',index=False)
    pd.DataFrame(rows,columns=['base','segment','n_unique','base_mae','P104_mae']).to_csv(OUT/'P104_segments.csv',index=False)
    (OUT/'P104_selection.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
def test():
    tr,q,C,p,D,pv,M,Mq,N,Nq,G,Gq,H,Hq,T4,P98,r=test_arrays()
    base=pd.read_csv(ROOT/'deliverables/P103/P103_INDUCTIVE_EXPLORATORY_not_submitted.csv');assert base.id.equals(q.id)
    z=np.load(ROOT/'p100_work/test_pressure_features.npz');F,Fq=z['F'],z['Fq']
    z=np.load(ROOT/'p100_work/test_fieldgate_ref.npz');S,T=z['S'],z['T']
    pr=ref_proxy(tr,C,p,M,N,G,H,F,r,S,T)['p100']
    A,B=crossfit(tr.reset_index(drop=True),q.reset_index(drop=True))
    g,gq=graph(tr,tr),graph(tr,q)
    print('auxiliary features built',flush=True)
    a,b=proxy(tr,C,M,H,F,g,pr,A)
    print('reference anchor',float(abs(tr.discount-a).mean()),flush=True)
    out,e,eq=experts(tr,q,C,D,M,Mq,H,Hq,F,Fq,g,gq,A,B,a,base.discount.to_numpy())
    forest=pd.read_csv(ROOT/'p104_work/guard_test_expert.csv');assert forest.id.equals(q.id)
    ex={'forest':forest.forest.to_numpy(),**out}
    np.savez_compressed(ROOT/'p104_work/test_cache.npz',id=q.id.to_numpy(str),idx=np.arange(len(tr)),p100=pr,p103_proxy=a,p102_proxy=b,A=A,B=B,G=g,Gq=gq,E=e,Eq=eq)
    pd.DataFrame({'id':q.id,**ex}).to_csv(ROOT/'p104_work/test_specialists.csv',index=False)
    diag={}
    for name in ['INDUCTIVE','TRANSDUCTIVE']:
        base=pd.read_csv(ROOT/f'deliverables/P103/P103_{name}_EXPLORATORY_not_submitted.csv');assert base.id.equals(q.id)
        w=base.discount.to_numpy();pred=route(q,w,ex)
        assert len(pred)==3000 and np.isfinite(pred).all() and ((pred>=0)&(pred<=100)).all()
        assert pd.read_csv(ROOT/'artifacts/data/sample_submission.csv').id.equals(q.id)
        path=OUT/f'P104_{name}_EXPLORATORY_not_submitted.csv'
        pd.DataFrame({'id':q.id,'discount':pred}).to_csv(path,index=False)
        v=pd.read_csv(path);assert v.id.equals(q.id) and v.id.is_unique and np.allclose(v.discount,pred,rtol=0,atol=1e-10)
        diag[name]={'rows':len(pred),'changed':int((abs(pred-w)>1e-12).sum()),'mean_abs_change':float(abs(pred-w).mean()),'min':float(pred.min()),'max':float(pred.max()),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    (OUT/'P104_selected_test_integrity.json').write_text(json.dumps(diag,indent=2));print(diag,flush=True)
if __name__=='__main__':
    oof();test()
