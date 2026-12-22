"""Fast, fold-matched P7 local median and geographic diagnostics."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from research.campagne_01 import validation as val

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
T=val.T
SEED=537031


def price(x):
    p=x.price_mad.to_numpy(float)
    return np.where(p<1000,p*1000,p)


def dist_rows(tr,q):
    tp,qp=price(tr),price(q)
    ty,qy=tr.reg_year.to_numpy(float),q.reg_year.to_numpy(float)
    tk,qk=tr.km.to_numpy(float),q.km.to_numpy(float)
    tm,qm=~np.isfinite(tk),~np.isfinite(qk)
    tl=np.log1p(np.where(tm,0,np.maximum(tk,0))/10000)
    ql=np.log1p(np.where(qm,0,np.maximum(qk,0))/10000)
    tmake,qmake=tr.make.astype(str).to_numpy(),q.make.astype(str).to_numpy()
    tmodel,qmodel=tr.model.astype(str).to_numpy(),q.model.astype(str).to_numpy()
    tcity,qcity=tr.city.astype(str).to_numpy(),q.city.astype(str).to_numpy()
    tp=np.log(np.maximum(tp,1)); qp=np.log(np.maximum(qp,1))
    all_d=[]
    for i in range(len(q)):
        d=np.sqrt(((ty-qy[i])/3.)**2+(np.abs(tp-qp[i])/.35)**2+
            ((tl-ql[i])/.7)**2*(~tm)*(~qm[i])+
            (1.5*(tm!=qm[i]))**2+(2*(tmake!=qmake[i]))**2+
            (2*(tmodel!=qmodel[i]))**2+(.4*(tcity!=qcity[i]))**2)
        all_d.append(d)
    return all_d


def weighted_median(values,weights):
    o=np.argsort(values);v=values[o];w=weights[o]
    return float(v[np.searchsorted(np.cumsum(w),.5*w.sum(),side="left")])


def partial_rank_corr(x,y,controls):
    x=np.asarray(x,float);y=np.asarray(y,float);c=np.asarray(controls,float)
    ok=np.isfinite(x)&np.isfinite(y)&np.isfinite(c).all(axis=1)
    a=np.column_stack([np.ones(ok.sum()),c[ok]])
    rx,ry=rankdata(x[ok]),rankdata(y[ok])
    ex=rx-a@np.linalg.lstsq(a,rx,rcond=None)[0]
    ey=ry-a@np.linalg.lstsq(a,ry,rcond=None)[0]
    return float(np.corrcoef(ex,ey)[0,1])


def main():
    val.protocols["p7_density"]=(SEED,False)
    saved=np.load(OUT/"density_integration_reference.npz")
    ref={int(i):(int(f),float(p)) for i,f,p in zip(saved["idx"],saved["fold"],saved["reference"])}
    local=[];geo=[];frames=[]
    for fold,(itr,iva) in enumerate(val.partitions("p7_density")[:2],1):
        assert all(ref[int(i)][0]==fold for i in iva)
        base=np.array([ref[int(i)][1] for i in iva])
        tr=T.iloc[itr].reset_index(drop=True);q=T.iloc[iva].reset_index(drop=True)
        dd=dist_rows(tr,q);ytr=tr.discount.to_numpy(float)
        for j,rid in enumerate(iva):
            d=dd[j];o=np.argsort(d)
            for k in (20,50):
                nn=o[:k];h=max(float(d[nn[-1]]),1e-6)
                w=np.exp(-.5*(d[nn]/h)**2)
                local.append({"fold":fold,"idx":int(rid),"k":k,"baseline":float(base[j]),
                    "local_weighted_median":weighted_median(ytr[nn],w),
                    "distance_k":h,"target":float(q.discount.iloc[j])})
        err=q.discount.to_numpy(float)-base
        g=q[["city","lat","lon","seller_type","price_firm","reg_year","km"]].copy()
        g["idx"]=iva;g["fold"]=fold;g["base_prediction"]=base
        g["abs_error"]=np.abs(err);g["signed_error"]=err
        g["km_missing"]=q.km.isna().astype(int).to_numpy()
        frames.append(g)
    full=pd.concat(frames,ignore_index=True)
    for c in ("lat","lon"):
        controls=np.column_stack([full.base_prediction,np.log1p(2026-full.reg_year),
            full.km_missing,full.price_firm,(full.seller_type=="dealer").to_numpy(float)])
        geo.append({"city":"PARTIAL_RANK_CORR_"+c,"n":len(full),
            "mae":partial_rank_corr(full[c],full.abs_error,controls),
            "signed_error_corr":partial_rank_corr(full[c],full.signed_error,controls)})
    city=full.groupby("city",dropna=False).agg(n=("idx","size"),mae=("abs_error","mean"),
        signed_error_median=("signed_error","median")).reset_index()
    geo.extend(city.to_dict("records"))
    loc=pd.DataFrame(local)
    summary=loc.groupby(["fold","k"]).apply(lambda g:pd.Series({
        "baseline_mae":float(np.mean(np.abs(g.target-g.baseline))),
        "local_mae":float(np.mean(np.abs(g.target-g.local_weighted_median))),
        "fixed_25pct_blend_mae":float(np.mean(np.abs(g.target-(.75*g.baseline+.25*g.local_weighted_median)))),
        "n":len(g)}),include_groups=False).reset_index()
    loc.to_csv(OUT/"local_median_oof.csv",index=False,float_format="%.7f")
    summary.to_csv(OUT/"local_median_summary.csv",index=False,float_format="%.7f")
    pd.DataFrame(geo).to_csv(OUT/"geographic_oof_screen.csv",index=False,float_format="%.7f")
    print("Local median versus baseline on the same two P7 folds")
    print(summary.to_string(index=False))
    print("Geography on the same folds, city n>=50")
    gd=pd.DataFrame(geo)
    print(gd[gd.city.astype(str).str.startswith("PARTIAL")|gd.n.fillna(0).ge(50)].to_string(index=False))


if __name__=="__main__":main()
