"""Diagnostic descriptif des résidus archivés, sans entraînement."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k]="1"
from pathlib import Path
import hashlib, json, time
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.model_selection import KFold
from research.campagne_p55.run import price_reference

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
SHA="a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0"

def bootstrap(y,seller,rng):
    codes,labels=pd.factorize(seller.astype(str)); ng=len(labels)
    order=np.argsort(y,kind="stable"); yy=y[order]; sc=codes[order]
    med=[]; avg=[]
    for _ in range(50):
        ix=rng.integers(0,ng,size=(200,ng))
        counts=np.array([np.bincount(row,minlength=ng) for row in ix])
        w=counts[:,sc]; cum=np.cumsum(w,axis=1); n=cum[:,-1]
        lo=np.argmax(cum>=((n-1)//2+1)[:,None],axis=1)
        hi=np.argmax(cum>=(n//2+1)[:,None],axis=1)
        med.extend((yy[lo]+yy[hi])/2); avg.extend((w@yy)/n)
    med=np.asarray(med); avg=np.asarray(avg)
    return med,avg

def rho(x,y):
    if len(x)<3 or np.ptp(x)==0 or np.ptp(y)==0: return None
    return float(spearmanr(x,y).statistic)

def conditional(x,y,a,d,mask):
    xx=[]; yy=[]
    for cell in np.unique((a*3+d)[mask]):
        m=mask&((a*3+d)==cell)
        if m.sum()<12: continue
        u=rankdata(x[m])/(m.sum()+1); v=rankdata(y[m])/(m.sum()+1)
        xx.extend(u-u.mean()); yy.extend(v-v.mean())
    if len(xx)<3: return None,len(xx)
    return float(np.corrcoef(xx,yy)[0,1]),len(xx)

def main():
    start=time.perf_counter()
    path=ROOT/"data/train.csv"; assert hashlib.sha256(path.read_bytes()).hexdigest()==SHA
    d=pd.read_csv(path,usecols=lambda c:c!="n_messages")
    with np.load(ROOT/"research/campagne_p55/oof_aligned.npz",allow_pickle=False) as z:
        assert np.array_equal(z["id"],d.id.to_numpy(dtype=str))
        fold=z["fold"].copy(); s11=z["s11"].copy()
    with np.load(ROOT/"research/campagne_p45/oof_aligned.npz",allow_pickle=False) as z:
        assert np.array_equal(z["id"],d.id.to_numpy(dtype=str))
        assert np.allclose(z["adaptive"],s11,rtol=0,atol=1e-12)
        s9=z["s9"].copy()
    A=np.empty(len(d)); B=A.copy(); D=A.copy(); gap=A.copy()
    for j,(it,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1):
        assert np.array_equal(iv,np.flatnonzero(fold==j))
        with np.load(ROOT/f"research/campagne_p36/fold_{j}.npz",allow_pickle=False) as z:
            assert np.array_equal(z["idx"],iv) and np.allclose(z["s9"],s9[iv],rtol=0,atol=1e-12)
            A[iv],B[iv],D[iv]=z["A"],z["B"],z["D"]
        gap[iv]=price_reference(d.iloc[it],[d.iloc[iv]])[0]
    t=(d.price_firm.eq(0)&d.reg_year.le(2011)&d.km.isna()).to_numpy()
    ix=np.flatnonzero(t); assert len(ix)==492
    y=(d.discount.to_numpy(float)-s11)[t]; f=fold[t]; seller=d.seller_id.to_numpy()[t]
    g=gap[t]; ratio=np.exp(g); a=A[t]; b=B[t]; dd=D[t]
    age=d.reg_year.to_numpy()[t]; typ=d.seller_type.to_numpy()[t]
    groups={"all":np.ones(len(y),bool),"ratio_lt_08":ratio<.8,
        "ratio_08_1":(ratio>=.8)&(ratio<1),"ratio_1_125":(ratio>=1)&(ratio<1.25),
        "ratio_ge_125":ratio>=1.25,"year_le_2005":age<=2005,
        "year_2006_08":(age>=2006)&(age<=2008),"year_2009_11":age>=2009,
        "dealer":typ=="dealer","private":typ=="private"}
    rng=np.random.default_rng(750075); stats={}
    for name,m in groups.items():
        if not m.any(): continue
        med,avg=bootstrap(y[m],seller[m],rng)
        q=.05/(2*len(groups))
        stats[name]=dict(n=int(m.sum()),mean=float(y[m].mean()),median=float(np.median(y[m])),
            median_ci_corrected=np.quantile(med,[q,1-q]).tolist(),
            mean_ci95=np.quantile(avg,[.025,.975]).tolist(),
            fold_median=[float(np.median(y[m&(f==j)])) if np.any(m&(f==j)) else None for j in range(1,6)])
    ac=np.searchsorted(np.quantile(a,[1/3,2/3]),a)
    dc=np.searchsorted(np.quantile(dd,[1/3,2/3]),dd)
    cr,used=conditional(g,y,ac,dc,np.ones(len(y),bool))
    foldcorr=[conditional(g,y,ac,dc,f==j)[0] for j in range(1,6)]
    # Fixed within-cell ranks, seller-cluster bootstrap of their moments.
    xx=np.full(len(y),np.nan); yy=xx.copy()
    cell=ac*3+dc
    for k in np.unique(cell):
        m=cell==k
        if m.sum()<12: continue
        u=rankdata(g[m])/(m.sum()+1); v=rankdata(y[m])/(m.sum()+1)
        xx[m]=u-u.mean(); yy[m]=v-v.mean()
    ok=np.isfinite(xx); codes,labels=pd.factorize(seller[ok].astype(str)); ng=len(labels)
    moments=np.column_stack([xx[ok]*yy[ok],xx[ok]**2,yy[ok]**2])
    sums=np.zeros((ng,3)); np.add.at(sums,codes,moments)
    boot=[]
    for _ in range(100):
        sample=rng.integers(0,ng,size=(100,ng)); z=sums[sample].sum(axis=1)
        boot.extend(z[:,0]/np.sqrt(z[:,1]*z[:,2]))
    ci=np.quantile(boot,[.025,.975]).tolist()
    correlations={k:dict(ratio_vs_feature=rho(g,v),feature_vs_residual=rho(v,y))
                  for k,v in [("A",a),("B",b),("D",dd)]}
    correlations["ratio_vs_residual"]=rho(g,y)
    correlations["ratio_minus_A_vs_residual"]=rho(g-a,y)
    correlations["ratio_minus_D_vs_residual"]=rho(g-dd,y)
    gate=bool(abs(cr)>=.15 and (ci[0]>0 or ci[1]<0) and
              sum(v is not None and v*cr>0 for v in foldcorr)>=4)
    sensitivity={}
    with np.load(ROOT/"research/campagne_p73/oof_aligned.npz",allow_pickle=False) as z:
        assert np.array_equal(z["id"],d.id.to_numpy(dtype=str))
        for k,seed in enumerate(z["seeds"]):
            r=d.discount.to_numpy(float)[t]-z["pred"][k,t,0]
            sensitivity[str(seed)]=dict(mean=float(r.mean()),median=float(np.median(r)))
    result=dict(n=len(y),seed=220319,groups=stats,correlations=correlations,
        conditional=dict(rho=cr,n=used,fold=foldcorr,ci95_fixed_rank_bootstrap=ci),
        ratio_quantiles=np.quantile(ratio,[0,.1,.25,.5,.75,.9,1]).tolist(),
        p73_sensitivity=sensitivity,phase2_gate=gate,seconds=time.perf_counter()-start)
    (OUT/"diagnostic.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf8")
    print(json.dumps(result,indent=2,ensure_ascii=False))

if __name__=="__main__": main()
