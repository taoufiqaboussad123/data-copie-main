"""Exploratory P103 tree of three experts; convex blends on disjoint observable regimes.
The graph + hedonic route uses official covariates including test, conditional on rules.
The inductive control uses ONLY train comparator covariates. No Kaggle action.
"""
import os,sys,json,hashlib
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
# Import evaluation before historical module paths are added.
from evaluate import load,masks,score,boot,SEEDS,d
for p in ['p99_work','p100_work','p101_work','p102_work']:sys.path.insert(0,str(ROOT/p))
from p99_replay import test_arrays
from calibrate_hedonic import compact
from anchorcal import ref_proxy
from residual import smooth_lad
from market_graph import graph
from graph_varying import design,fit
from nested_router import features,censored,med
import numpy as np,pandas as pd
OUT=ROOT/'deliverables/P103'
def rules():
    return {
        'INDUCTIVE':[('firm','nested::expert_0',.3),('dealer_flex','varying_inductive::vary1_relative_0.06_1.0_0',.3),('private_flex_known','graph::inductive_lad_relative',.3)],
        'TRANSDUCTIVE':[('firm','nested::expert_0',.3),('dealer_flex','varying::vary1_relative_0.06_1.0_0',.3),('private_flex_known','manifold::graph_hedonic_lad_relative',.3)]}
def route(q,base,ex,rr):
    m=masks(q);weight=np.zeros(len(q));pred=np.asarray(base).copy()
    for seg,k,w in rr:
        pred+=w*m[seg]*(np.asarray(ex[k])-base);weight+=w*m[seg]
    assert (weight<=1).all() and np.isfinite(pred).all()
    return np.maximum(0,pred)
def oof():
    x=load()
    a=pd.concat([pd.read_csv(ROOT/f'p103_work/varying_inductive_{s}_{f}.csv').assign(seed=s) for s in SEEDS for f in range(1,6)]).sort_values(['seed','idx']).reset_index(drop=True)
    assert np.array_equal(x[['seed','idx','fold']].values,a[['seed','idx','fold']].values) and np.allclose(x[['y','P100']],a[['y','P100']],rtol=0,atol=1e-9)
    for c in a.columns.difference(['seed','idx','fold','y','P100']):x['varying_inductive::'+c]=a[c]
    out={};m=masks(d.iloc[x.idx]);segs=[]
    for name,rr in rules().items():
        p=route(d.iloc[x.idx],x.P102_plus,x,rr);x[name]=p
        out[name]={'rules':rr}
        for b in ['P100','P102_plus']:
            out[name][b]={'mae':score(x,p,b)[0],'gain':score(x,p,b)[1],'wins':score(x,p,b)[2],'seed_gains':score(x,p,b)[3:],'bootstrap_95':boot(x,p,b).tolist()}
        for seg,mask in m.items():
            if seg not in ['firm','dealer_flex','private_flex_known','private_flex_missing','global']:continue
            for b in ['P100','P102_plus']:
                segs.append([name,seg,int(mask.sum()/2),b,float(np.abs(x.y[mask]-x[b][mask]).mean()),float(np.abs(x.y[mask]-p[mask]).mean()),float((np.abs(x.y[mask]-x[b][mask])-np.abs(x.y[mask]-p[mask])).mean())])
    pd.DataFrame(segs,columns=['candidate','segment','n_unique','reference','base_mae','mae','segment_gain']).to_csv(OUT/'P103_segments.csv',index=False)
    for s in SEEDS:
        x.loc[x.seed.eq(s),['idx','id','fold','y','P100','P102_plus','INDUCTIVE','TRANSDUCTIVE']].to_csv(OUT/f'oof_{s}.csv',index=False)
    (OUT/'P103_selection.json').write_text(json.dumps(out,indent=2))
    print(json.dumps(out,indent=2),flush=True)
    return out
def test():
    tr,q,C,p,D,pv,M,Mq,N,Nq,G,Gq,H,Hq,T4,P98,r=test_arrays()
    base=pd.read_csv(ROOT/'deliverables/P102/P102_PLUS_EXPLORATORY_not_submitted.csv');p100=pd.read_csv(ROOT/'deliverables/P100/P100_candidate_not_submitted.csv')
    assert base.id.equals(q.id) and p100.id.equals(q.id)
    b=base.discount.to_numpy();pq=p100.discount.to_numpy()
    z=np.load(ROOT/'p100_work/test_pressure_features.npz');F,Fq=z['F'],z['Fq']
    z=np.load(ROOT/'p100_work/test_fieldgate_ref.npz');S,T=z['S'],z['T']
    ref=ref_proxy(tr,C,p,M,N,G,H,F,r,S,T);pr=ref['p100'];E,Eq=compact(H,M),compact(Hq,Mq)
    print('anchor done',flush=True)
    i,j=graph(tr,tr),graph(tr,q);z=np.load(ROOT/'p103_work/market_all_graph.npz');a,aa=z['train'],z['test']
    z=np.load(ROOT/'p103_work/market_manifold_all.npz');h,hh=z['train'],z['test']
    X=np.c_[C[:,:37],M,E,F];V=np.c_[D[:,:37],Mq,Eq,Fq];y=tr.discount.to_numpy();ex={}
    ex['graph::inductive_lad_relative']=smooth_lad(np.c_[X,i],y,pr,np.c_[V,j],pq,'relative',.10,1.)
    ex['manifold::graph_hedonic_lad_relative']=smooth_lad(np.c_[X,a,h],y,pr,np.c_[V,aa,hh],pq,'relative',.10,1.)
    for key,A,B in [('varying_inductive',i,j),('varying',a,aa)]:
        Z,W=design(tr,q,C,D,M,Mq,E,Eq,F,Fq,A,B,True)
        ex[key+'::vary1_relative_0.06_1.0_0']=fit(tr,q,C,D,pr,pq,Z,W,'relative',.06,1.,False)
    print('market specialists done',flush=True)
    X,V,*_=features(tr,q)
    ex['nested::expert_0']=med(censored(X,V,y,'raw',np.ones(len(tr))))
    pd.DataFrame({'id':q.id,'P100':pq,'P102_plus':b,**ex}).to_csv(ROOT/'p103_work/test_experts.csv',index=False)
    report={}
    for name,rr in rules().items():
        out=route(q,b,ex,rr)
        assert len(out)==3000 and np.isfinite(out).all() and ((out>=0)&(out<=100)).all()
        assert pd.read_csv(ROOT/'artifacts/data/sample_submission.csv').id.equals(q.id)
        path=OUT/f'P103_{name}_EXPLORATORY_not_submitted.csv'
        pd.DataFrame({'id':q.id,'discount':out}).to_csv(path,index=False)
        verify=pd.read_csv(path);assert verify.id.equals(q.id) and np.allclose(verify.discount,out,rtol=0,atol=1e-10)
        report[name]={'rows':len(out),'changed':int((abs(out-b)>1e-12).sum()),'mean_abs_change':float(abs(out-b).mean()),'min':float(out.min()),'max':float(out.max()),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    (OUT/'P103_test_integrity.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
if __name__=='__main__':
    oof();test()
