"""Audit des masses et décisions archivées, sans entraînement."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k]="1"
from pathlib import Path
import hashlib,json,time
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
def main():
    start=time.perf_counter()
    path=ROOT/"data/train.csv"
    assert hashlib.sha256(path.read_bytes()).hexdigest()=="a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0"
    d=pd.read_csv(path,usecols=["id","discount","price_firm"])
    y=d.discount.to_numpy(float); flex=d.price_firm.eq(0).to_numpy()
    assert np.all(y>=0) and not np.any((y>0)&(y<.3))
    with np.load(ROOT/"research/campagne_p45/oof_aligned.npz",allow_pickle=False) as z:
        assert np.array_equal(z["id"],d.id.to_numpy(dtype=str))
        fold=z["fold"].copy(); s9=z["s9"].copy(); s11=z["adaptive"].copy()
    s8=np.full(len(d),np.nan); p22=s8.copy(); p0=s8.copy(); pm=s8.copy()
    for f in range(1,6):
        with np.load(ROOT/f"research/campagne_p22/fold_{f}.npz",allow_pickle=False) as z:
            ix=z["idx"]; assert np.array_equal(ix,np.flatnonzero(fold==f))
            for dst,key in ((s8,"s8"),(p22,"shared"),(p0,"p0_shared"),(pm,"pm_shared")):
                dst[ix]=z[key]
    assert np.isfinite([s8,p22,p0,pm,s9,s11]).all()
    assert np.max(abs(s9-.75*s8-.25*p22))<1e-10
    assert np.all((p0>=0)&(p0<=1)&(pm>=0)&(pm<=1))
    p3=(1-p0)*pm; L=p0+p3
    assert np.all(L<=1+1e-12)
    def zone(p): return np.where(p<=.15,0,np.where(p<=.45,1,2))
    def exact(p,a): return np.isclose(p,a,atol=1e-8,rtol=0)
    def masks(p):
        return dict(exact_0=exact(p,0),exact_03=exact(p,.3),
            pres_0=abs(p)<=.05+1e-12,pres_03=abs(p-.3)<=.05+1e-12,
            zone_0=zone(p)==0,zone_03=zone(p)==1)
    actual=np.where(y==0,0,np.where(y==.3,1,2))
    methods={"S8":s8,"P22":p22,"S9":s9,"S11":s11,"S11_arrondi":np.round(s11,1)}
    tables=[]; transitions=[]; summary={}
    for name,p in methods.items():
        summary[name]={}
        for pop,mask in (("tous",np.ones(len(d),bool)),("negociables",flex),("fermes",~flex)):
            summary[name][pop]=dict(n=int(mask.sum()),mae=float(abs(y[mask]-p[mask]).mean()),
                **{k:int((v&mask).sum()) for k,v in masks(p).items()})
            for k,sel in masks(p).items():
                take=mask&sel
                tables.append(dict(method=name,pop=pop,zone=k,n=int(take.sum()),
                    y0=int((take&(actual==0)).sum()),y03=int((take&(actual==1)).sum()),
                    other=int((take&(actual==2)).sum()),
                    mae=float(abs(y[take]-p[take]).mean()) if take.any() else None))
    for n1,n2 in (("S8","S9"),("S9","S11")):
        a,b=methods[n1],methods[n2]
        for pop,mask in (("tous",np.ones(len(d),bool)),("negociables",flex)):
            for i in range(3):
                for j in range(3):
                    take=mask&(zone(a)==i)&(zone(b)==j)
                    transitions.append(dict(avant=n1,apres=n2,pop=pop,zone_avant=i,zone_apres=j,
                        n=int(take.sum()),y0=int((take&(actual==0)).sum()),
                        y03=int((take&(actual==1)).sum()),
                        gain=float((abs(y[take]-a[take])-abs(y[take]-b[take])).sum()/mask.sum())))
    calibration=[]; scores={}
    pops={"tous":np.ones(len(d),bool),"negociables":flex,
          "S11_zone0":zone(s11)==0,"S11_zone03":zone(s11)==1}
    for name,pr,truth,eligible in (("p0",p0,y==0,np.ones(len(d),bool)),
            ("p3",p3,y==.3,np.ones(len(d),bool)),("L",L,y<=.3,np.ones(len(d),bool)),
            ("pm_conditionnel",pm,y<=.3,y>0)):
        scores[name]={}
        for pop,mask in pops.items():
            ix=mask&eligible
            scores[name][pop]=dict(n=int(ix.sum()),mean_p=float(pr[ix].mean()) if ix.any() else None,
                rate=float(truth[ix].mean()) if ix.any() else None,
                brier=float(((pr[ix]-truth[ix])**2).mean()) if ix.any() else None)
            bins=np.minimum((pr*5).astype(int),4)
            for b in range(5):
                take=ix&(bins==b)
                if take.any():
                    calibration.append(dict(prob=name,pop=pop,bin=b,n=int(take.sum()),
                        mean_p=float(pr[take].mean()),rate=float(truth[take].mean()),
                        brier=float(((pr[take]-truth[take])**2).mean())))
    atom0=p0>=.5; atom3=(p0<.5)&(L>=.5)
    mismatch=dict(p0_rule=int((atom0&~exact(p22,0)).sum()),
                  p3_rule=int((atom3&~exact(p22,.3)).sum()),
                  other_rule=int((~atom0&~atom3&(exact(p22,0)|exact(p22,.3))).sum()))
    with np.load(ROOT/"research/campagne_p28/fold_1.npz",allow_pickle=False) as z:
        ix=z["idx"]; assert np.array_equal(ix,np.flatnonzero(fold==1))
        qq=z["raw_q"]; lo=z["raw_lo"]; hi=z["raw_hi"]
        p28=dict(n=len(ix),q_shape=list(qq.shape),monotone=bool(np.all(np.diff(qq,axis=1)>=-1e-10)),
            p0_max_diff=float(abs(z["raw_p0"]-p0[ix]).max()),
            pm_max_diff=float(abs(z["raw_pm"]-pm[ix]).max()),
            amount_max_diff=float(abs(z["raw_amount"]-p22[ix]).max()),
            bounds_ok=bool(np.all(qq>=lo[:,None]-1e-10) and np.all(qq<=hi[:,None]+1e-10)))
    for name,rows in (("zones.csv",tables),("transitions.csv",transitions),("calibration.csv",calibration)):
        pd.DataFrame(rows).to_csv(OUT/name,index=False,encoding="utf8")
    result=dict(n=len(d),n_flexible=int(flex.sum()),actual_atoms=[int((y==0).sum()),int((y==.3).sum())],
        methods=summary,probability_scores=scores,p22_atom_rule_mismatches=mismatch,
        p28_first_fold=p28,geo_delta_quantiles=np.quantile(s11-s9,[0,.1,.5,.9,1]).tolist(),
        seconds=time.perf_counter()-start)
    (OUT/"results.json").write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf8")
    print("P82",round(result["seconds"],2),"s",mismatch,p28)
if __name__=="__main__": main()
