"""P13-bis: first-fold convergence diagnosis/stabilization only."""
from pathlib import Path
import hashlib,json,time,platform
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from research.campagne_01 import validation as val,decote as dec
from sklearn.model_selection import KFold
from research.campagne_p13 import run_luna_high as p13
from kit.data import DATA

ROOT=Path(__file__).resolve().parents[2]
SEED=947123
BOOT_UNUSED=120026
OLD_MAXITER=150
NEW_MAXITER=600
F=Path(__file__).resolve().parent/"run_20261214_184449_bis"


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()


def trace_opt(theta0,variant,X,Z,g0,seller,y,maxiter):
    h=[]
    def record(x,it):
        f,g=p13.objective_gradient(x,variant,X,Z,g0,seller,y)
        dx,b,k,gamma=p13.unpack(x,variant,X.shape[1],Z.shape[1])
        soft=p13.TAU*np.logaddexp(0.,(b[seller]+k[seller]*(g0-X@dx)+Z@gamma)/p13.TAU)
        h.append({"iteration":int(it),"objective":float(f),"gradient_inf":float(np.max(np.abs(g))),
            "delta_norm":float(np.linalg.norm(dx)),"delta_max_abs":float(np.max(np.abs(dx))) if len(dx) else 0.,
            "b_norm":float(np.linalg.norm(b)),"k_min":float(k.min()),"k_max":float(k.max()),
            "gamma_norm":float(np.linalg.norm(gamma)),"softplus_cap_count":int(np.sum(soft>=100.))})
    record(theta0,0)
    def callback(xk): record(np.asarray(xk,float),len(h))
    res=minimize(p13.objective_gradient,theta0,args=(variant,X,Z,g0,seller,y),method="L-BFGS-B",jac=True,
        bounds=bounds(variant,X.shape[1],Z.shape[1]),callback=callback,
        options={"maxiter":maxiter,"ftol":1e-9,"gtol":1e-6})
    final_f,final_g=p13.objective_gradient(res.x,variant,X,Z,g0,seller,y)
    if not h or h[-1]["iteration"]!=int(res.nit): record(res.x,int(res.nit))
    return res,h,float(final_f),final_g


def bounds(variant,dx,dz):
    n=2+2+dz if variant=="A" else dx+2+2+dz
    kpos=2 if variant=="A" else dx+2
    b=[(None,None)]*n;b[kpos]=(1.,80.);b[kpos+1]=(1.,80.)
    return b


def finite_difference(theta,variant,X,Z,g0,seller,y):
    f,g=p13.objective_gradient(theta,variant,X,Z,g0,seller,y)
    nums=[]
    for j in range(len(theta)):
        h=1e-6*max(1.,abs(float(theta[j])))
        up=theta.copy();dn=theta.copy();up[j]+=h;dn[j]-=h
        fp=p13.objective_gradient(up,variant,X,Z,g0,seller,y)[0]
        fm=p13.objective_gradient(dn,variant,X,Z,g0,seller,y)[0]
        nums.append((fp-fm)/(2*h))
    nums=np.asarray(nums);err=np.abs(nums-g)/(1+np.abs(nums)+np.abs(g))
    return {"n_parameters":len(theta),"max_scaled_abs_error":float(err.max()),
        "median_scaled_abs_error":float(np.median(err)),"objective":float(f)}


def cond_stats(mat):
    s=np.linalg.svd(np.asarray(mat,float),compute_uv=False)
    return {"shape":list(mat.shape),"largest_singular":float(s[0]),"smallest_singular":float(s[-1]),
        "condition_number":float(s[0]/s[-1]) if s[-1]>0 else float("inf"),
        "effective_rank_tol_1e-10":int(np.sum(s>s[0]*1e-10))}


def hessian_stats(theta,variant,X,Z,g0,seller,y):
    d=len(theta); H=np.empty((d,d),float)
    for j in range(d):
        h=2e-4*max(1.,abs(float(theta[j])))
        up=theta.copy();dn=theta.copy();up[j]+=h;dn[j]-=h
        gp=p13.objective_gradient(up,variant,X,Z,g0,seller,y)[1]
        gm=p13.objective_gradient(dn,variant,X,Z,g0,seller,y)[1]
        H[:,j]=(gp-gm)/(2*h)
    H=(H+H.T)/2
    ev=np.linalg.eigvalsh(H);abs_ev=np.abs(ev)
    nonzero=abs_ev[abs_ev>1e-10]
    return {"dimension":d,"eigen_min":float(ev.min()),"eigen_max":float(ev.max()),
        "negative_eigenvalues":int(np.sum(ev< -1e-8)),"near_zero_eigenvalues":int(np.sum(abs_ev<=1e-8)),
        "absolute_condition_number_nonzero":float(abs_ev.max()/nonzero.min()) if len(nonzero) else None,
        "eigenvalues":ev.tolist()}


def parameter_scales(theta,variant,X,Z,g0,seller):
    d,b,k,gamma=p13.unpack(theta,variant,X.shape[1],Z.shape[1]); correction=X@d
    g=g0-correction;u=b[seller]+k[seller]*g+Z@gamma
    m=np.minimum(100.,p13.TAU*np.logaddexp(0.,u/p13.TAU))
    def qs(a):return {f"q{q}":float(np.quantile(a,q/100)) for q in (0,5,25,50,75,95,100)}
    return {"delta_norm":float(np.linalg.norm(d)),"delta_max_abs":float(np.max(np.abs(d))) if len(d) else 0.,
        "value_correction_logmad":qs(correction),"b_by_seller":b.tolist(),"k_by_seller":k.tolist(),
        "gamma_norm":float(np.linalg.norm(gamma)),"g":qs(g),"u":qs(u),"prediction":qs(m),
        "cap_count":int(np.sum(u>=p13.TAU*np.log(np.expm1(100/p13.TAU))))}


def full_block_norms(theta,X,Z,g0,seller,y,variant):
    _,g=p13.objective_gradient(theta,variant,X,Z,g0,seller,y)
    dx=X.shape[1];dz=Z.shape[1]
    if variant=="A": blocks={"b":g[:2],"k":g[2:4],"gamma":g[4:]}
    else:blocks={"delta":g[:dx],"b":g[dx:dx+2],"k":g[dx+2:dx+4],"gamma":g[dx+4:]}
    return {k:float(np.linalg.norm(v)) for k,v in blocks.items()}


def main():
    if F.exists():raise FileExistsError(F)
    F.mkdir(parents=True)
    run_start=time.perf_counter()
    train=val.T.copy();n=len(train)
    parts=list(KFold(5,shuffle=True,random_state=SEED).split(train))
    expected_fold=np.zeros(n,int)
    for j,(_,iv) in enumerate(parts,1):expected_fold[iv]=j
    with np.load(ROOT/"research/campagne_p13/run_20261214_183343/indices.npz",allow_pickle=False) as z:
        assert np.array_equal(parts[0][0],z["train_fold1"])
        assert np.array_equal(parts[0][1],z["valid_fold1"])
    p9=p13.ordered_oof(ROOT/"research/campagne_p9/lambda12_oof_predictions.npz","lambda1",n,expected_fold)
    p10=p13.ordered_oof(ROOT/"research/campagne_p10/rank2_full_oof_predictions.npz","rank2",n,expected_fold)
    ref50=.5*(p9+p10)
    itr,iva=parts[0];fold=1
    s7_hash_before=sha(ROOT/"submissions/submission7_blend_s5_s6.csv")
    original=val.T.loc[iva,"discount"].copy();yback=val.Y.copy()
    val.Y=dec.Y=yback.copy();val.T.loc[iva,"discount"]=np.nan;val.Y[iva]=np.nan
    try:
        tr,va=val.T.iloc[itr],val.T.iloc[iva]
        ridge_seed=SEED+100*fold+37
        g0tr,g0va,_=dec.ridge(tr,va,ridge_seed,False,5,affiche=False)
        train_neg=tr.price_firm.eq(0).to_numpy()
        x,z,xv,zv,st,sv,year_origin=p13.raw_blocks(tr,va,train_neg)
        X,Z,Xv,Zv,px,pz=p13.prepare_blocks(x,z,xv,zv,train_neg)
        ytr=tr.discount.to_numpy(float)[train_neg];g=g0tr[train_neg];s=st[train_neg]
        startA=p13.make_start_A(X[train_neg],Z[train_neg],g,s,ytr)
        fitA,histA,funA,gradA=trace_opt(startA,"A",X[train_neg],Z[train_neg],g,s,ytr,OLD_MAXITER)
        if not fitA.success:raise RuntimeError(f"A failed to converge in bis diagnostic: {fitA.message}")
        thetaB0=np.r_[np.zeros(X.shape[1]),fitA.x]
        parity_train=float(np.max(np.abs(p13.predict(fitA.x,"A",X[train_neg],Z[train_neg],g,s)-
            p13.predict(thetaB0,"B",X[train_neg],Z[train_neg],g,s))))
        parity_loss=float(abs(p13.objective_gradient(fitA.x,"A",X[train_neg],Z[train_neg],g,s,ytr)[0]-
            p13.objective_gradient(thetaB0,"B",X[train_neg],Z[train_neg],g,s,ytr)[0]))
        if parity_train>1e-12 or parity_loss>1e-12:raise RuntimeError("B delta=0 does not reproduce A")
        grad_init_fd=finite_difference(thetaB0,"B",X[train_neg],Z[train_neg],g,s,ytr)
        fitB,histB,funB,gradB=trace_opt(thetaB0,"B",X[train_neg],Z[train_neg],g,s,ytr,NEW_MAXITER)
        grad_end_fd=finite_difference(fitB.x,"B",X[train_neg],Z[train_neg],g,s,ytr)
        diag={"objective_history_A":histA,"objective_history_B":histB,
            "optimizer_A":{"success":bool(fitA.success),"message":str(fitA.message),"nit":int(fitA.nit),
                "fun":float(funA),"gradient_inf":float(np.max(np.abs(gradA))),
                "gradient_block_norms":full_block_norms(fitA.x,X[train_neg],Z[train_neg],g,s,ytr,"A")},
            "optimizer_B":{"success":bool(fitB.success),"message":str(fitB.message),"nit":int(fitB.nit),
                "fun":float(funB),"gradient_inf":float(np.max(np.abs(gradB))),
                "gradient_block_norms":full_block_norms(fitB.x,X[train_neg],Z[train_neg],g,s,ytr,"B")},
            "B_initialization":{"source":"A converged parameters; delta=0",
                "objective_A":float(funA),"objective_B_delta0":float(p13.objective_gradient(thetaB0,"B",X[train_neg],Z[train_neg],g,s,ytr)[0]),
                "prediction_max_abs_difference":parity_train,"loss_abs_difference":parity_loss,
                "gradient_block_norms":full_block_norms(thetaB0,X[train_neg],Z[train_neg],g,s,ytr,"B")},
            "finite_difference":{"B_initial":grad_init_fd,"B_final":grad_end_fd},
            "condition_numbers":{"X":cond_stats(X[train_neg]),"Z":cond_stats(Z[train_neg]),
                "X_plus_Z":cond_stats(np.column_stack([X[train_neg],Z[train_neg]])),
                "full_linear_predictor_design":cond_stats(np.column_stack([
                    X[train_neg],(s==0).astype(float),(s==1).astype(float),
                    g*(s==0),g*(s==1),Z[train_neg]]))},
            "hessian_B_initial":hessian_stats(thetaB0,"B",X[train_neg],Z[train_neg],g,s,ytr),
            "hessian_B_final":hessian_stats(fitB.x,"B",X[train_neg],Z[train_neg],g,s,ytr),
            "parameter_scales_B_initial":parameter_scales(thetaB0,"B",X[train_neg],Z[train_neg],g,s),
            "parameter_scales_B_final":parameter_scales(fitB.x,"B",X[train_neg],Z[train_neg],g,s),
            "feature_preprocessing":{"year_origin_negotiable_train":year_origin,
                "X":px.audit(),"Z":pz.audit()},
            "ridge_gap_train_quantiles":{f"q{q}":float(np.quantile(g0tr[train_neg],q/100)) for q in (0,5,25,50,75,95,100)},
            "external_validation_rows":int(len(iva)),"external_targets_used_for_fit":False}
        (F/"optimizer_diagnostics.json").write_text(json.dumps(diag,indent=2),encoding="utf-8")
        pd.DataFrame(histA).assign(model="A").to_csv(F/"objective_history_A.csv",index=False,float_format="%.12g")
        pd.DataFrame(histB).assign(model="B").to_csv(F/"objective_history_B.csv",index=False,float_format="%.12g")
        if not fitB.success:
            raise RuntimeError(f"B did not converge after {NEW_MAXITER} iterations: {fitB.message}")
        # Only compute validation MAE after both optimizers report convergence.
        yva=original.to_numpy(float);p12=ref50[iva]
        pA=p13.predict(fitA.x,"A",Xv,Zv,g0va,sv);pB=p13.predict(fitB.x,"B",Xv,Zv,g0va,sv)
        fixed=va.price_firm.eq(1).to_numpy();pA[fixed]=0.;pB[fixed]=0.
        scores={"fold":1,"n":len(iva),"A_mae":float(np.mean(np.abs(yva-pA))),
            "B_mae":float(np.mean(np.abs(yva-pB))),"P12_ref50_mae":float(np.mean(np.abs(yva-p12))),
            "gain_P12_minus_A":float(np.mean(np.abs(yva-p12))-np.mean(np.abs(yva-pA))),
            "gain_P12_minus_B":float(np.mean(np.abs(yva-p12))-np.mean(np.abs(yva-pB))),
            "gain_A_minus_B":float(np.mean(np.abs(yva-pA))-np.mean(np.abs(yva-pB)))}
        np.savez_compressed(F/"fold1_predictions.npz",idx=iva,fold=np.ones(len(iva),int),truth=yva,
            P12_ref50=p12,A=pA,B=pB)
        (F/"fold1_scores.json").write_text(json.dumps(scores,indent=2),encoding="utf-8")
        segments={"all":np.ones(len(va),bool),"firm":va.price_firm.eq(1).to_numpy(),
            "negotiable":va.price_firm.eq(0).to_numpy(),
            "neg_dealer":(va.price_firm.eq(0)&va.seller_type.eq("dealer")).to_numpy(),
            "neg_private":(va.price_firm.eq(0)&va.seller_type.eq("private")).to_numpy(),
            "neg_km_missing":(va.price_firm.eq(0)&va.km.isna()).to_numpy(),
            "neg_km_observed":(va.price_firm.eq(0)&va.km.notna()).to_numpy(),
            "neg_old_km_missing":(va.price_firm.eq(0)&va.reg_year.le(2011)&va.km.isna()).to_numpy(),
            "P12_le8":p12<=8,"P12_gt8_le15":(p12>8)&(p12<=15),"P12_gt15":p12>15,
            "target_ge15_diagnostic":yva>=15}
        rows=[]
        for name,mask in segments.items():
            if mask.any():
                for model,pred in [("A",pA),("B",pB),("P12_ref50",p12)]:
                    rows.append({"segment":name,"n":int(mask.sum()),"model":model,
                        "mae":float(np.mean(np.abs(yva[mask]-pred[mask]))),
                        "pct_y_lt_pred":float(np.mean(yva[mask]<pred[mask])),
                        "pct_y_le_pred":float(np.mean(yva[mask]<=pred[mask]))})
        pd.DataFrame(rows).to_csv(F/"fold1_segments.csv",index=False,float_format="%.10f")
        status={"status":"fold1_converged","old_maxiter":OLD_MAXITER,"new_maxiter":NEW_MAXITER,
            "config_change":"only maxiter increased; all other objective, features, initial point, tolerances, bounds unchanged",
            "scores":scores,"elapsed_seconds":time.perf_counter()-run_start,
            "reserved_splits_used":[],"S7_sha256_before":s7_hash_before,
            "S7_hash_unchanged":sha(ROOT/"submissions/submission7_blend_s5_s6.csv")==s7_hash_before,
            "submission_created_or_uploaded":False}
        (F/"status.json").write_text(json.dumps(status,indent=2),encoding="utf-8")
        print(json.dumps(status,indent=2),flush=True)
    except Exception as e:
        # Capture convergence diagnostics before stopping; never score an unconverged fit.
        err={"status":"stopped_during_first_fold","error":repr(e),
            "elapsed_seconds":time.perf_counter()-run_start,"reserved_splits_used":[],
            "S7_sha256_before":s7_hash_before,"S7_sha256_after":sha(ROOT/"submissions/submission7_blend_s5_s6.csv"),
            "no_validation_score_for_unconverged_B":True}
        (F/"failure.json").write_text(json.dumps(err,indent=2),encoding="utf-8")
        raise
    finally:
        val.T.loc[iva,"discount"]=original;val.Y=dec.Y=yback

if __name__=="__main__":main()
