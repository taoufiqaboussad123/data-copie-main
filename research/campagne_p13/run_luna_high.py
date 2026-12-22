"""P13 Luna High: fixed Ridge value (A) vs jointly learned value (B)."""
from pathlib import Path
import hashlib,json,time,platform
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import KFold
from research.campagne_01 import validation as val,decote as dec
from kit.data import DATA

ROOT=Path(__file__).resolve().parents[2]
SEED=947123
BOOT_SEED=120026
N_FOLDS=5
EPS=0.10
TAU=0.25
MAX_ITER=150
F=Path(__file__).resolve().parent/"run_20261214_183343"
S7=ROOT/"submissions/submission7_blend_s5_s6.csv"
P9=ROOT/"research/campagne_p9/lambda12_oof_predictions.npz"
P10=ROOT/"research/campagne_p10/rank2_full_oof_predictions.npz"
P12_AUDIT=ROOT/"research/campagne_p12/audit.json"


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()


def ordered_oof(path,key,n,expected_fold):
    with np.load(path,allow_pickle=False) as z:
        idx=z["idx"].astype(int); fold=z["fold"].astype(int); pred=z[key].astype(float)
    if len(idx)!=n or not np.array_equal(np.sort(idx),np.arange(n)):
        raise RuntimeError(f"{path.name}: indices do not cover the training rows exactly")
    if not np.array_equal(fold,expected_fold[idx]):
        raise RuntimeError(f"{path.name}: fold ids differ from KFold(947123)")
    out=np.full(n,np.nan); out[idx]=pred
    if not np.isfinite(out).all(): raise RuntimeError(f"{path.name}: nonfinite OOF predictions")
    return out


def raw_blocks(train,valid,train_neg):
    """Raw P13 X/Z blocks; the year origin is learned only from train."""
    z=val.normalized(train,"deux"); w=val.normalized(valid,"deux")
    year_origin=float(z.reg_year.iloc[np.flatnonzero(train_neg)].mean())
    def build(t):
        yc=t.reg_year.to_numpy(float)-year_origin
        missing=t.km.isna().to_numpy(float)
        km=np.log1p(t.km.to_numpy(float))
        motor=np.log(np.maximum(t.engine_l.to_numpy(float),1e-8))
        x=pd.DataFrame({"year":t.reg_year.to_numpy(float),"year_c2":yc**2,
            "log1p_km":km,"km_absent":missing,"year_c_x_km_absent":yc*missing,
            "log_engine_l":motor,"fiscal_power":t.fiscal_power.to_numpy(float),
            "first_owner":t.first_owner.to_numpy(float)},index=t.index)
        q=pd.DataFrame({"log1p_n_photos":np.log1p(np.maximum(0,t.n_photos.to_numpy(float))),
            "log1p_desc_length":np.log1p(np.maximum(0,t.desc_length.to_numpy(float))),
            "title_length":t.title_length.to_numpy(float),
            "log1p_seller_n_ads":np.log1p(np.maximum(0,t.seller_n_ads.to_numpy(float))),
            "log1p_seller_since_months":np.log1p(np.maximum(0,t.seller_since_months.to_numpy(float))),
            "phone_verified":t.phone_verified.to_numpy(float)},index=t.index)
        return x,q
    x,zx=build(z); xv,zv=build(w)
    seller_map={"dealer":0,"private":1}
    s_train=train.seller_type.map(seller_map)
    s_valid=valid.seller_type.map(seller_map)
    if s_train.isna().any() or s_valid.isna().any(): raise RuntimeError("Unknown seller type")
    return x,zx,xv,zv,s_train.to_numpy(int),s_valid.to_numpy(int),year_origin


class FoldPreprocessor:
    def __init__(self,continuous,binary):
        self.continuous=list(continuous); self.binary=list(binary)
    def fit(self,df):
        self.medians={}; self.means={}; self.scales={}; self.keep_cont=[]; self.keep_bin=[]
        for c in self.continuous:
            a=pd.to_numeric(df[c],errors="coerce").to_numpy(float)
            med=float(np.nanmedian(a))
            if not np.isfinite(med): raise RuntimeError(f"No finite median for {c}")
            a=np.where(np.isfinite(a),a,med); mu=float(a.mean()); sd=float(a.std())
            self.medians[c]=med; self.means[c]=mu; self.scales[c]=sd
            if sd>1e-12: self.keep_cont.append(c)
        for c in self.binary:
            a=pd.to_numeric(df[c],errors="coerce").to_numpy(float)
            med=float(np.nanmedian(a))
            if not np.isfinite(med): raise RuntimeError(f"No finite binary median for {c}")
            a=np.where(np.isfinite(a),a,med); mu=float(a.mean())
            self.medians[c]=med; self.means[c]=mu
            if np.ptp(a)>1e-12: self.keep_bin.append(c)
        self.columns=self.keep_cont+self.keep_bin
        return self
    def transform(self,df):
        out=[]
        for c in self.keep_cont:
            a=pd.to_numeric(df[c],errors="coerce").to_numpy(float)
            a=np.where(np.isfinite(a),a,self.medians[c])
            out.append((a-self.means[c])/self.scales[c])
        for c in self.keep_bin:
            a=pd.to_numeric(df[c],errors="coerce").to_numpy(float)
            a=np.where(np.isfinite(a),a,self.medians[c])
            out.append(a-self.means[c])
        return np.column_stack(out).astype(np.float64) if out else np.zeros((len(df),0),np.float64)
    def audit(self):
        return {"continuous":self.keep_cont,"binary":self.keep_bin,"dropped_constant":
            [c for c in self.continuous+self.binary if c not in self.columns],
            "imputation_medians":self.medians,"training_means":self.means,"training_scales":self.scales}


def prepare_blocks(x,z,xv,zv,train_rows):
    x_cont=["year","year_c2","log1p_km","year_c_x_km_absent","log_engine_l","fiscal_power"]
    x_bin=["km_absent","first_owner"]
    z_cont=["log1p_n_photos","log1p_desc_length","title_length","log1p_seller_n_ads","log1p_seller_since_months"]
    z_bin=["phone_verified"]
    px=FoldPreprocessor(x_cont,x_bin).fit(x.iloc[train_rows])
    pz=FoldPreprocessor(z_cont,z_bin).fit(z.iloc[train_rows])
    return px.transform(x),pz.transform(z),px.transform(xv),pz.transform(zv),px,pz


def unpack(theta,variant,dx,dz):
    pos=0
    if variant=="B": delta=theta[:dx]; pos=dx
    else: delta=np.zeros(dx,float)
    b=theta[pos:pos+2]; pos+=2
    k=theta[pos:pos+2]; pos+=2
    gamma=theta[pos:pos+dz]
    return delta,b,k,gamma


def predict(theta,variant,X,Z,g0,seller):
    delta,b,k,gamma=unpack(theta,variant,X.shape[1],Z.shape[1])
    g=g0-X@delta
    u=b[seller]+k[seller]*g+Z@gamma
    m=TAU*np.logaddexp(0.,u/TAU)
    return np.minimum(100.,m)


def objective_gradient(theta,variant,X,Z,g0,seller,y):
    n=len(y); dx=X.shape[1]; dz=Z.shape[1]
    delta,b,k,gamma=unpack(theta,variant,dx,dz)
    g=g0-X@delta
    u=b[seller]+k[seller]*g+Z@gamma
    soft=TAU*np.logaddexp(0.,u/TAU)
    m=np.minimum(100.,soft)
    err=m-y
    root=np.sqrt(err*err+EPS*EPS)
    J=float(np.mean(root-EPS))
    q=np.zeros(n,float)
    active=soft<100.
    q[active]=err[active]*expit(u[active]/TAU)/(n*root[active])
    gb=np.bincount(seller,weights=q,minlength=2)
    gk=np.bincount(seller,weights=q*g,minlength=2)
    gg=Z.T@q+.01*gamma
    gk+=5e-5*(k-20.)
    J+=.005*float(gamma@gamma)+.01*float(np.sum(((k-20.)/20.)**2))
    grad=[gb,gk,gg]
    if variant=="B":
        xd=X@delta
        J+=.02*float(np.mean((xd/.10)**2))+.005*float(np.sum((delta/.10)**2))
        gd=-X.T@(k[seller]*q)+(4./n)*X.T@xd+delta
        grad=[gd,gb,gk,gg]
    return J,np.concatenate(grad).astype(float)


def make_start_A(X,Z,g0,seller,y):
    b=np.array([np.median(y[seller==s]-20.*g0[seller==s]) for s in (0,1)],float)
    return np.r_[b,np.array([20.,20.]),np.zeros(Z.shape[1])]


def fit_variant(variant,X,Z,g0,seller,y,startA=None):
    if variant=="A":
        x0=make_start_A(X,Z,g0,seller,y)
        kpos=2
    else:
        if startA is None: raise ValueError("B starts from fitted A")
        x0=np.r_[np.zeros(X.shape[1]),startA]
        kpos=X.shape[1]+2
    bounds=[(None,None)]*len(x0)
    bounds[kpos]=(1.,80.); bounds[kpos+1]=(1.,80.)
    result=minimize(objective_gradient,x0,args=(variant,X,Z,g0,seller,y),method="L-BFGS-B",jac=True,
        bounds=bounds,options={"maxiter":MAX_ITER,"ftol":1e-9,"gtol":1e-6})
    if not result.success:
        raise RuntimeError(f"{variant} did not converge: {result.message}; nit={result.nit}")
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise RuntimeError(f"{variant} returned nonfinite estimates")
    return result


def finite_difference_check(X,Z,g0,seller,y):
    # Internal-only technical diagnostic; no validation labels or score involved.
    n=min(128,len(y)); X0=X[:n];Z0=Z[:n];g00=g0[:n];s0=seller[:n];y0=y[:n]
    theta=np.r_[np.linspace(-1.,1.,X.shape[1]),np.array([3.,4.,18.,23.]),np.linspace(-.2,.2,Z.shape[1])]
    f,g=objective_gradient(theta,"B",X0,Z0,g00,s0,y0)
    idx=np.unique(np.linspace(0,len(theta)-1,min(12,len(theta)),dtype=int));errs=[]
    for j in idx:
        h=1e-6*max(1.,abs(theta[j])); up=theta.copy();dn=theta.copy();up[j]+=h;dn[j]-=h
        fp=objective_gradient(up,"B",X0,Z0,g00,s0,y0)[0]
        fm=objective_gradient(dn,"B",X0,Z0,g00,s0,y0)[0]
        num=(fp-fm)/(2*h); errs.append(abs(num-g[j])/(1+abs(num)+abs(g[j])))
    worst=float(max(errs,default=0.))
    if worst>2e-5: raise RuntimeError(f"Gradient finite-difference check failed: {worst}")
    return {"n_rows":n,"coordinates_checked":idx.tolist(),"max_scaled_abs_error":worst}


def monotone_check(theta,variant,X,Z,g0,seller):
    delta,b,k,gamma=unpack(theta,variant,X.shape[1],Z.shape[1])
    i=0; grp=int(seller[i]); v0=-g0[i] # arbitrary fixed reference; p-v0 below traverses g values
    p=np.linspace(v0-2.,v0+2.,101)
    g=p-v0-X[i]@delta
    u=b[grp]+k[grp]*g+Z[i]@gamma
    m=np.minimum(100.,TAU*np.logaddexp(0.,u/TAU))
    if np.any(np.diff(m)<-1e-12): raise RuntimeError(f"{variant}: monotonicity check failed")
    return float(np.min(np.diff(m)))


def cluster_bootstrap(y,losses,seller_id):
    codes,levels=pd.factorize(pd.Series(seller_id).astype(str),sort=True)
    n_groups=len(levels); n=len(y)
    sums=np.column_stack([np.bincount(codes,minlength=n_groups)]+[
        np.bincount(codes,weights=losses[:,j],minlength=n_groups) for j in range(losses.shape[1])])
    rng=np.random.default_rng(BOOT_SEED); out=np.empty((5000,losses.shape[1]))
    for start in range(0,5000,100):
        draw=rng.integers(n_groups,size=(100,n_groups))
        agg=sums[draw].sum(axis=1)
        out[start:start+len(draw)]=agg[:,1:]/agg[:,:1]
    labels=["A","B","ref50"]
    pairs=[("A_minus_B",0,1),("ref50_minus_B",2,1),("ref50_minus_A",2,0)]
    result={}
    for name,i,j in pairs:
        d=out[:,i]-out[:,j]
        result[name]={"gain":float(np.mean(losses[:,i]-losses[:,j])),
            "ci95":[float(np.quantile(d,.025)),float(np.quantile(d,.975))]}
    return result,n_groups


def segments(df,ref):
    return {"all":np.ones(len(df),bool),"firm":df.price_firm.eq(1).to_numpy(),
        "negotiable":df.price_firm.eq(0).to_numpy(),
        "neg_dealer":(df.price_firm.eq(0)&df.seller_type.eq("dealer")).to_numpy(),
        "neg_private":(df.price_firm.eq(0)&df.seller_type.eq("private")).to_numpy(),
        "neg_km_missing":(df.price_firm.eq(0)&df.km.isna()).to_numpy(),
        "neg_km_observed":(df.price_firm.eq(0)&df.km.notna()).to_numpy(),
        "neg_old_km_missing":(df.price_firm.eq(0)&df.reg_year.le(2011)&df.km.isna()).to_numpy(),
        "p12_le_8":(ref<=8).to_numpy(),
        "p12_gt8_le15":((ref>8)&(ref<=15)).to_numpy(),
        "p12_gt15":(ref>15).to_numpy(),
        "target_ge15_diagnostic":df.discount.ge(15).to_numpy()}


def main():
    if F.exists(): raise FileExistsError(f"Refusing to overwrite {F}")
    F.mkdir(parents=True)
    t0=time.perf_counter()
    # Source references and reserved split files are not opened except the official P9/P10 OOFs.
    train=val.T.copy(); y=train.discount.to_numpy(float); n=len(train)
    kf=KFold(n_splits=5,shuffle=True,random_state=SEED)
    parts=list(kf.split(train)); expected_fold=np.zeros(n,int)
    for j,(_,iv) in enumerate(parts,1): expected_fold[iv]=j
    if not np.array_equal(np.sort(np.flatnonzero(expected_fold)),np.arange(n)):
        raise RuntimeError("Invalid outer split coverage")
    p9=ordered_oof(P9,"lambda1",n,expected_fold)
    p10=ordered_oof(P10,"rank2",n,expected_fold)
    ref50=.5*(p9+p10)
    expected_ref=3.1590342975
    ref_mae=float(np.mean(np.abs(y-ref50)))
    if abs(ref_mae-expected_ref)>1e-9: raise RuntimeError(f"P12 50/50 parity failed: {ref_mae}")
    s7_hash=sha(S7)
    hashes={"train":sha(DATA/"train.csv"),"p9_oof":sha(P9),"p10_oof":sha(P10),
            "p12_audit":sha(P12_AUDIT),"s7_csv":s7_hash,
            "run_script":sha(Path(__file__))}
    np.savez_compressed(F/"indices.npz",expected_fold=expected_fold,
        **{f"train_fold{j+1}":parts[j][0] for j in range(5)},
        **{f"valid_fold{j+1}":parts[j][1] for j in range(5)})
    idx_oof=[]; fold_oof=[]; predA=np.full(n,np.nan);predB=np.full(n,np.nan)
    g0tr_full=np.full((5,n),np.nan);g0va_full=np.full((5,n),np.nan)
    configs=[]; fold_metrics=[]; segment_rows=[]; optimizer_rows=[]
    started_loop=time.perf_counter()
    for fold,(itr,iva) in enumerate(parts,1):
        fold_start=time.perf_counter()
        # Mask labels before any estimator or transformation sees this outer holdout.
        original=val.T.loc[iva,"discount"].copy(); yback=val.Y.copy()
        val.Y=dec.Y=yback.copy();val.T.loc[iva,"discount"]=np.nan;val.Y[iva]=np.nan
        try:
            tr,va=val.T.iloc[itr],val.T.iloc[iva]
            ridge_seed=SEED+100*fold+37
            g0tr,g0va,_=dec.ridge(tr,va,ridge_seed,False,5,affiche=False)
            if not np.isfinite(g0tr).all() or not np.isfinite(g0va).all():
                raise RuntimeError(f"Fold {fold}: nonfinite Ridge gaps")
            p_train=np.log(val.normalized(tr,"deux").price_mad.to_numpy(float))
            p_valid=np.log(val.normalized(va,"deux").price_mad.to_numpy(float))
            v0tr=p_train-g0tr;v0va=p_valid-g0va
            train_neg=tr.price_firm.eq(0).to_numpy()
            x,z,xv,zv,s_train,s_valid,year_origin=raw_blocks(tr,va,train_neg)
            X,Z,Xv,Zv,px,pz=prepare_blocks(x,z,xv,zv,train_neg)
            ytr=tr.discount.to_numpy(float)[train_neg]
            gtr=g0tr[train_neg]; st=s_train[train_neg]
            if fold==1:
                gradcheck=finite_difference_check(X[train_neg],Z[train_neg],gtr,st,ytr)
            else: gradcheck=None
            fitA=fit_variant("A",X[train_neg],Z[train_neg],gtr,st,ytr)
            fitB=fit_variant("B",X[train_neg],Z[train_neg],gtr,st,ytr,fitA.x)
            # Same A coefficients and delta=0 must reproduce A exactly in B's parameterization.
            thetaB0=np.r_[np.zeros(X.shape[1]),fitA.x]
            check_a=predict(fitA.x,"A",X[train_neg],Z[train_neg],gtr,st)
            check_b=predict(thetaB0,"B",X[train_neg],Z[train_neg],gtr,st)
            parity=float(np.max(np.abs(check_a-check_b)))
            if parity>1e-12: raise RuntimeError(f"Fold {fold}: delta=0 A/B parity failed")
            pvA=predict(fitA.x,"A",Xv,Zv,g0va,s_valid)
            pvB=predict(fitB.x,"B",Xv,Zv,g0va,s_valid)
            fixed=va.price_firm.eq(1).to_numpy();pvA[fixed]=0.;pvB[fixed]=0.
            if not np.isfinite(pvA).all() or not np.isfinite(pvB).all(): raise RuntimeError("Nonfinite validation prediction")
            min_mon_A=monotone_check(fitA.x,"A",Xv,Zv,g0va,s_valid)
            min_mon_B=monotone_check(fitB.x,"B",Xv,Zv,g0va,s_valid)
            predA[iva]=pvA;predB[iva]=pvB;g0tr_full[fold-1,itr]=g0tr;g0va_full[fold-1,iva]=g0va
            truth=original.to_numpy(float);ref=ref50[iva]
            scoreA=float(np.mean(np.abs(truth-pvA)));scoreB=float(np.mean(np.abs(truth-pvB)))
            scoreR=float(np.mean(np.abs(truth-ref)))
            fold_metrics.append({"fold":fold,"n":len(iva),"mae_A":scoreA,"mae_B":scoreB,
                "mae_ref50":scoreR,"gain_A_minus_B":scoreA-scoreB,
                "gain_ref50_minus_B":scoreR-scoreB,"gain_ref50_minus_A":scoreR-scoreA,
                "elapsed_seconds":time.perf_counter()-fold_start})
            # Segment evaluation occurs only after all predictions for this holdout are fixed.
            va_eval=va.copy();va_eval["discount"]=truth
            pred_df=pd.DataFrame({"A":pvA,"B":pvB,"ref50":ref},index=va.index)
            for name,mask in segments(va_eval,pd.Series(ref,index=va.index)).items():
                if not mask.any(): continue
                yy=truth[mask]; mm={k:v[mask] for k,v in {"A":pvA,"B":pvB,"ref50":ref}.items()}
                for model,pred in mm.items():
                    segment_rows.append({"fold":fold,"segment":name,"model":model,"n":int(mask.sum()),
                        "mae":float(np.mean(np.abs(yy-pred))),"pct_y_lt_pred":float(np.mean(yy<pred)),
                        "pct_y_le_pred":float(np.mean(yy<=pred))})
            dx,bA,kA,gA=unpack(fitA.x,"A",X.shape[1],Z.shape[1])
            dx,bB,kB,gB=unpack(fitB.x,"B",X.shape[1],Z.shape[1])
            xdelta=X@dx
            optimizer_rows += [
                {"fold":fold,"model":"A","success":bool(fitA.success),"nit":int(fitA.nit),
                 "objective":float(fitA.fun),"gradient_inf_norm":float(np.max(np.abs(fitA.jac))),
                 "k_dealer":float(kA[0]),"k_private":float(kA[1]),"k_at_bound":int(np.sum((kA<1.00001)|(kA>79.99999))),
                 "delta_effect_q05":0.,"delta_effect_median":0.,"delta_effect_q95":0.,
                 "b_dealer":float(bA[0]),"b_private":float(bA[1]),"gamma_norm":float(np.linalg.norm(gA)),
                 "parity_delta0_max_abs":parity,"monotonicity_min_increment":min_mon_A,
                 "gradient_check_max_error":gradcheck["max_scaled_abs_error"] if gradcheck else np.nan,
                 "message":str(fitA.message)},
                {"fold":fold,"model":"B","success":bool(fitB.success),"nit":int(fitB.nit),
                 "objective":float(fitB.fun),"gradient_inf_norm":float(np.max(np.abs(fitB.jac))),
                 "k_dealer":float(kB[0]),"k_private":float(kB[1]),"k_at_bound":int(np.sum((kB<1.00001)|(kB>79.99999))),
                 "delta_effect_q05":float(np.quantile(xdelta[train_neg],.05)),
                 "delta_effect_median":float(np.median(xdelta[train_neg])),
                 "delta_effect_q95":float(np.quantile(xdelta[train_neg],.95)),
                 "b_dealer":float(bB[0]),"b_private":float(bB[1]),"gamma_norm":float(np.linalg.norm(gB)),
                 "parity_delta0_max_abs":parity,"monotonicity_min_increment":min_mon_B,
                 "gradient_check_max_error":gradcheck["max_scaled_abs_error"] if gradcheck else np.nan,
                 "message":str(fitB.message)}]
            configs.append({"fold":fold,"ridge_seed":ridge_seed,"year_origin_train_negotiable":year_origin,
                "X_preprocessor":px.audit(),"Z_preprocessor":pz.audit(),
                "A_parameters":fitA.x.tolist(),"B_parameters":fitB.x.tolist(),
                "B_delta_parameter_names":px.columns,"seller_group_order":["dealer","private"]})
            idx_oof.append(iva);fold_oof.append(np.full(len(iva),fold))
            print({"fold":fold,"mae_A":scoreA,"mae_B":scoreB,"mae_ref50":scoreR,
                "elapsed_fold_seconds":time.perf_counter()-fold_start,
                "elapsed_total_seconds":time.perf_counter()-started_loop},flush=True)
        finally:
            val.T.loc[iva,"discount"]=original;val.Y=dec.Y=yback
    if not np.isfinite(predA).all() or not np.isfinite(predB).all(): raise RuntimeError("OOF predictions incomplete")
    if sha(S7)!=s7_hash: raise RuntimeError("S7 changed during P13")
    ids=np.concatenate(idx_oof);fold_ids=np.concatenate(fold_oof)
    np.savez_compressed(F/"oof_predictions.npz",idx=ids,fold=fold_ids,
        ref50=ref50[ids],p9_lambda1=p9[ids],p10_rank2=p10[ids],A=predA[ids],B=predB[ids],
        ridge_gap_train_by_outer=g0tr_full,ridge_gap_valid_by_outer=g0va_full)
    pd.DataFrame(fold_metrics).to_csv(F/"scores_by_fold.csv",index=False,float_format="%.10f")
    pd.DataFrame(segment_rows).to_csv(F/"scores_by_segment_and_fold.csv",index=False,float_format="%.10f")
    opt_df=pd.DataFrame(optimizer_rows);opt_df.to_csv(F/"optimizer_diagnostics.csv",index=False,float_format="%.10f")
    truth=val.Y.copy(); losses=np.column_stack([np.abs(truth-predA),np.abs(truth-predB),np.abs(truth-ref50)])
    boot,n_sellers=cluster_bootstrap(truth,losses,train.seller_id)
    overall={"A":float(losses[:,0].mean()),"B":float(losses[:,1].mean()),"ref50":float(losses[:,2].mean())}
    gains={"A_minus_B":{"gain":overall["A"]-overall["B"],"ci95":boot["A_minus_B"]["ci95"]},
           "ref50_minus_B":{"gain":overall["ref50"]-overall["B"],"ci95":boot["ref50_minus_B"]["ci95"]},
           "ref50_minus_A":{"gain":overall["ref50"]-overall["A"],"ci95":boot["ref50_minus_A"]["ci95"]}}
    top5=train.seller_id.value_counts().head(5).index.astype(str)
    not_top5=~train.seller_id.astype(str).isin(top5).to_numpy()
    excluding_top5={k:float(losses[not_top5,j].mean()) for j,k in enumerate(["A","B","ref50"])}
    segment_global=[]
    all_segments=segments(train,pd.Series(ref50,index=train.index))
    for name,mask in all_segments.items():
        if not mask.any():continue
        for j,model in enumerate(["A","B","ref50"]):
            yy=truth[mask];pp=[predA,predB,ref50][j][mask]
            segment_global.append({"segment":name,"model":model,"n":int(mask.sum()),
                "mae":float(np.mean(np.abs(yy-pp))),"pct_y_lt_pred":float(np.mean(yy<pp)),
                "pct_y_le_pred":float(np.mean(yy<=pp))})
    pd.DataFrame(segment_global).to_csv(F/"scores_by_segment_oof.csv",index=False,float_format="%.10f")
    result={"reference":"P12 50/50 S5/S6, local OOF MAE 3.159032477651312",
        "oof_mae":overall,"gain_and_seller_cluster_bootstrap_95ci":gains,
        "folds":fold_metrics,"segments_global":"scores_by_segment_oof.csv",
        "large_seller_sensitivity":{"largest_five_sellers":top5.tolist(),"n_excluded":int((~not_top5).sum()),
            "mae_excluding_largest_five":excluding_top5},
        "bootstrap":{"draws":5000,"seed":BOOT_SEED,"seller_clusters":n_sellers},
        "decision_rule":{"B_gain_vs_ref_min":0.03,"min_folds_positive":4,
            "B_must_beat_A":True,"threshold_mae":3.1290342975},
        "reserved_splits_used":[],"test_csv_opened":False,"submission_s7_hash_unchanged":sha(S7)==s7_hash,
        "elapsed_seconds":time.perf_counter()-t0}
    (F/"summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    env={"python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__}
    try:
        import scipy,sklearn
        env.update({"scipy":scipy.__version__,"scikit_learn":sklearn.__version__})
    except Exception:pass
    cfg={"experiment":"P13 Luna High A vs B","seed":SEED,"outer_cv":"KFold shuffle seed947123",
        "folds":N_FOLDS,"ridge_calls_per_outer_fold":1,"ridge_target":"log(P*(1-discount/100))",
        "ridge_fit_args":{"grp":False,"n":5,"seed_formula":"947123+100*fold+37","affiche":False},
        "A":"delta fixed at zero; optimize b,k,gamma","B":"jointly optimize delta,b,k,gamma; B starts from A with delta=0",
        "model":{"tau":TAU,"epsilon":EPS,"maxiter":MAX_ITER,"ftol":1e-9,"gtol":1e-6,
            "k_bounds":[1,80],"one_start":True,"delta_regularization":{"value_mean":0.02,"coefficient":0.005},
            "gamma_l2":0.005,"slope_center":20,"slope_penalty":0.01},
        "OOF_reference":{"p9":"lambda1","p10":"rank2","blend":"arithmetic 50/50",
            "mae":ref_mae,"expected_mae":expected_ref},
        "input_hashes":hashes,"environment":env,"exclusive_official_train":True,
        "id_seller_id_n_messages_excluded_from_direct_features":True,"discount_only_training_target":True,
        "S7":{"path":"submissions/submission7_blend_s5_s6.csv","local_mae":3.15903,
            "sha256_before":s7_hash,"sha256_after":sha(S7)},"reserved_seeds_opened":[]}
    (F/"config.json").write_text(json.dumps(cfg,indent=2),encoding="utf-8")
    # Ensure references stayed byte-identical after the analysis.
    if {"p9_oof":sha(P9),"p10_oof":sha(P10),"p12_audit":sha(P12_AUDIT),"s7_csv":sha(S7)} != {
        "p9_oof":hashes["p9_oof"],"p10_oof":hashes["p10_oof"],"p12_audit":hashes["p12_audit"],"s7_csv":s7_hash}:
        raise RuntimeError("An archived reference file changed")
    print(json.dumps({"output":str(F),"summary":result,"environment":env},indent=2),flush=True)

if __name__=="__main__": main()
