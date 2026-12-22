"""P115: route-aware final mixture training with matched selected expert designs."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'p114_work'))
import importlib.util
spec=importlib.util.spec_from_file_location('p114_core',R/'p114_work/run.py');core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
gv,rr,d,SEEDS,route,read_csv,ci=core.gv,core.rr,core.d,core.SEEDS,core.route,core.read_csv,core.ci
import numpy as np,pandas as pd,json
from scipy.special import expit
from scipy.optimize import minimize
O=R/'deliverables/P115';D=R/'p115_work'
def fit(A,B,y,p,pq,plus,selected,lam,inside):
    # Weighted original-unit MAE / mean scale of training points.
    s=np.maximum(1,1+p);sq=np.maximum(1,1+pq);w=np.where(selected,1.,.25);w=w/w.sum()
    norm=w@s;w=w/norm
    pen=np.ones(A.shape[1]);pen[0]=.07
    mix=.3 if inside else 1.;base=(1-mix)*plus
    # Match regularization in the scale of deployed correction.
    reg=lam*mix**2
    def fn(beta):
        raw=p+s*(A@beta)
        # Smooth positive part, negligible except within .2 of zero.
        expert=.10*np.logaddexp(0,raw/.10)
        pred=base+mix*expert
        e=(pred-y)/s
        g=np.sqrt(e*e+.05**2)
        loss=w@(s*g)+reg*(pen@beta**2)
        grad=A.T@(w*s*(e/g)*mix*expit(raw/.10))+2*reg*pen*beta
        return loss,grad
    result=minimize(fn,np.zeros(A.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':350,'ftol':1e-10,'gtol':1e-8})
    out=np.maximum(0,pq+sq*(B@result.x))
    return out,dict(success=bool(result.success),nit=int(result.nit),loss=float(result.fun),init_loss=float(fn(np.zeros(A.shape[1]))[0]),action_abs_mean=float(np.mean(abs(out-pq))))
def run(s):
    f=1
    it,iv,C,p,V0,pv,M,Mq,T4=gv.cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv]
    H,Hq=gv.get_hed(s,f,it,iv);E,Eq=gv.compact(H,M),gv.compact(Hq,Mq)
    with np.load(R/f'p100_work/pressure_features_{s}_{f}.npz') as z:
        assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv);F,Fq=z['F'],z['Fq']
    with np.load(R/f'p101_work/anchorcal_ref_{s}_{f}.npz') as z:assert np.array_equal(z['it'],it);pr=z['p100']
    with np.load(R/f'p104_work/aligned_ref_{s}_{f}.npz') as z:
        assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv) and np.allclose(z['p100'],pr,rtol=0,atol=1e-12);plusref=z['p102']
    with np.load(R/'p103_work/market_all_graph.npz') as z:G,Gq=z['train'][it],z['train'][iv]
    with np.load(R/'p103_work/market_manifold_all.npz') as z:J,K=z['train'][it],z['train'][iv]
    b=read_csv(R/f'deliverables/P104/oof_P104_{s}.csv',iv,q);assert np.array_equal(b.id,q.id)
    pq=b.P100.to_numpy();plus=b.P102_plus.to_numpy();y=tr.discount.to_numpy()
    dea=read_csv(R/f'p103_work/varying_{s}_{f}.csv',iv,q)['vary1_relative_0.06_1.0_0'].to_numpy()
    pri=read_csv(R/f'p103_work/manifold_{s}_{f}.csv',iv,q)['graph_hedonic_lad_relative'].to_numpy()
    firm=read_csv(R/f'p103_work/nested_{s}_{f}.csv',iv,q).expert_0.to_numpy()
    forest=read_csv(R/f'p103_work/forest_{s}_{f}.csv',iv,q)['relative_cdf5_risk_0.0'].to_numpy()
    risk=read_csv(R/f'p104_work/risk_{s}_{f}.csv',iv,q);ridge=risk['ridge150_0.08'].to_numpy();tree=risk['tree3_0.16'].to_numpy()
    _,base=route(q,plus,firm,dea,pri,forest,ridge,tree);assert np.max(abs(base-b.P103T_P104))<=1e-8
    A,B=gv.design(tr,q,C,V0,M,Mq,E,Eq,F,Fq,G,Gq,True)
    X=np.c_[C[:,:37],M,E,F,G,J];V=np.c_[V0[:,:37],Mq,Eq,Fq,Gq,K]
    U,W=rr.design(X,V,pr,pq)
    flex=tr.price_firm.eq(0).to_numpy();private=tr.seller_type.eq('private').to_numpy();known=tr.km.notna().to_numpy()
    selA=flex&~private;selB=flex&private&known
    cols={};diag={}
    for mode,inside in [('focus_point',False),('route_risk',True)]:
        a,h=fit(A,B,y,pr,pq,plusref,selA,.06,inside)
        v,j=fit(U,W,y,pr,pq,plusref,selB,.10,inside)
        # primary both and branch-only diagnostic, same frozen route.
        _,pred=route(q,plus,firm,a,v,forest,ridge,tree)
        _,pa=route(q,plus,firm,a,pri,forest,ridge,tree)
        _,pb=route(q,plus,firm,dea,v,forest,ridge,tree)
        cols.update({mode:pred,mode+'_dealer':pa,mode+'_private':pb,mode+'_dea_expert':a,mode+'_pri_expert':v})
        diag[mode]={'dealer':h,'private':j}
    r=pd.DataFrame(dict(seed=s,idx=iv,id=q.id.to_numpy(),fold=f,y=q.discount.to_numpy(),seller_id=q.seller_id.to_numpy(),P104T=base,old_dealer_expert=dea,old_private_expert=pri,**cols))
    assert np.isfinite(r.select_dtypes('number')).all().all()
    assert (r.route_risk>=0).all() and (r.route_risk<=100).all()
    r.to_csv(D/f'pilot_{s}.csv',index=False);(D/f'fit_{s}.json').write_text(json.dumps(diag,indent=2))
    print(s,diag,flush=True);return r
if __name__=='__main__':
    r=pd.concat([run(s) for s in SEEDS],ignore_index=True);r.to_csv(O/'P115_OOF.csv',index=False)
    rows=[];seg=[]
    for scope,z in [('pooled',r),*list(r.groupby('seed'))]:
        for m in ['focus_point','route_risk','route_risk_dealer','route_risk_private']:
            g=abs(z.y-z.P104T)-abs(z.y-z[m]);lo,hi=ci(z,g)
            rows.append(dict(scope=scope,model=m,n=len(z),n_unique=z.idx.nunique(),mae=abs(z.y-z[m]).mean(),control=abs(z.y-z.P104T).mean(),gain=g.mean(),ci_lo=lo,ci_hi=hi))
        q=d.iloc[z.idx.to_numpy()].reset_index(drop=True);f=q.price_firm.eq(1);p=q.seller_type.eq('private');m=q.km.isna()
        for key,mask in [('dealer_flex',~f&~p),('private_known',~f&p&~m),('old_known',q.reg_year.le(2007)&~m),('missing',m),('firm',f)]:
            x=z.iloc[np.flatnonzero(mask)]
            seg.append(dict(scope=scope,segment=key,n=len(x),control=abs(x.y-x.P104T).mean(),focus=abs(x.y-x.focus_point).mean(),route=abs(x.y-x.route_risk).mean(),gain=(abs(x.y-x.P104T)-abs(x.y-x.route_risk)).mean()))
    a=pd.DataFrame(rows);a.to_csv(O/'P115_RESULTS.csv',index=False);print(a.to_string(index=False),flush=True)
    b=pd.DataFrame(seg);b.to_csv(O/'P115_SEGMENTS.csv',index=False);print(b.to_string(index=False),flush=True)
