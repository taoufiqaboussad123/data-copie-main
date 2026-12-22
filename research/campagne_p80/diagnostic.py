"""P80 : diagnostic descriptif du groupe P78, sans entraînement."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k]="1"
from pathlib import Path
import hashlib,json,time
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    start=time.perf_counter()
    manifest=json.loads((ROOT/"research/campagne_p46/submission11_manifest.json").read_text(encoding="utf8"))
    for name in ("data/train.csv","data/test.csv"):
        assert sha(ROOT/name)==manifest["sha256"][name]
    cols=["id","make","model","reg_year","km","price_mad","price_firm","city",
          "seller_type","seller_id","discount"]
    d=pd.read_csv(ROOT/"data/train.csv",usecols=cols)
    q=pd.read_csv(ROOT/"data/test.csv",usecols=[c for c in cols if c!="discount"])
    with np.load(ROOT/"research/campagne_p45/oof_aligned.npz",allow_pickle=False) as z:
        assert np.array_equal(z["id"],d.id.to_numpy(dtype=str))
        fold=z["fold"].copy(); pred=z["adaptive"].copy()
    with np.load(ROOT/"research/campagne_p36/oof_aligned.npz",allow_pickle=False) as z:
        assert np.array_equal(z["id"],d.id.to_numpy(dtype=str))
        assert np.array_equal(z["fold"],fold)
        A=z["A"].copy()
    for t in (d,q):
        t["price"]=t.price_mad.where(t.price_mad>=1000,t.price_mad*1000)
    def eligible(t):
        return t.price_firm.eq(0)&t.reg_year.between(2009,2011)&t.km.isna()
    base=eligible(d); selected=base.to_numpy() & (A>.15)
    assert selected.sum()==49
    g=d.loc[selected].copy()
    g["A"]=A[selected];g["fold"]=fold[selected];g["pred"]=pred[selected]
    g["e"]=g.discount-g.pred
    e=g.e.to_numpy(); p=g.pred.to_numpy(); y=g.discount.to_numpy()
    median=float(np.median(e))
    shifted=np.clip(p+median,0,100)
    base_loss=float(abs(e).mean()); shifted_loss=float(abs(y-shifted).mean())
    def stats(t):
        return dict(n=len(t),mae=float(abs(t.e).mean()),mean_residual=float(t.e.mean()),
            median_residual=float(t.e.median()),median_discount=float(t.discount.median()),
            zero_share=float(t.discount.eq(0).mean()),median_prediction=float(t.pred.median()))
    def quant(v):
        return np.quantile(v,[0,.1,.25,.5,.75,.9,1]).tolist()
    distributions={}
    for col in ("make","model","reg_year","city","seller_type"):
        distributions[col]=[{ "value":str(k),"n":int(v)} for k,v in
                            g[col].fillna("__absent__").value_counts().items()]
    # Bootstrap descriptif des 49 lignes déjà choisies, par vendeur.
    codes,labels=pd.factorize(g.seller_id.fillna("__absent__"))
    blocks=[np.flatnonzero(codes==j) for j in range(len(labels))]
    rng=np.random.default_rng(800080); draws=[]
    for _ in range(5000):
        ix=np.concatenate([blocks[k] for k in rng.integers(0,len(blocks),len(blocks))])
        draws.append([abs(e[ix]).mean(),e[ix].mean(),np.median(e[ix])])
    ci=np.quantile(draws,[.025,.975],axis=0).T.tolist()
    # Projection de fréquence descriptive. Aucun apprentissage de modèle.
    def price_band(t):
        return pd.cut(t.price,[-np.inf,50000,100000,150000,np.inf],
                      labels=["≤50k","50–100k","100–150k",">150k"]).astype(str)
    for t in (d,q):
        t["price_band"]=price_band(t)
        t["year_key"]=t.reg_year.astype(str)
        t["seller_key"]=t.seller_type.fillna("__absent__").astype(str)
    train=d.loc[base].copy(); train["hit"]=A[base.to_numpy()]>.15
    test=q.loc[eligible(q)].copy()
    projections={}
    for dims in (["year_key"],["year_key","seller_key"],["year_key","seller_key","price_band"]):
        rates=train.groupby(dims,observed=True).hit.agg(["mean","size"])
        mapped=test.join(rates,on=dims)
        covered=mapped["mean"].notna()
        expected=float(mapped.loc[covered,"mean"].sum())
        projections[" × ".join(dims)]=dict(covered=int(covered.sum()),
            expected_on_covered=expected,uncovered=int((~covered).sum()),
            lower=expected,upper=expected+int((~covered).sum()))
    p78=pd.read_csv(ROOT/"research/campagne_p78/contrastes_plis.csv")
    eligible_contrasts=p78[(p78.n>=40)&(p78.folds_ge8==5)]
    selection=dict(archived_rows=len(p78),dimensions=int(p78.dimensions.nunique()),
        rows_n40_five_folds=len(eligible_contrasts),
        rows_same_residual_sign_five=int((eligible_contrasts.same_sign_residual==5).sum()),
        rows_same_y_sign_five=int((eligible_contrasts.same_sign_y==5).sum()))
    result=dict(rule="price_firm=0, 2009<=reg_year<=2011, km absent, A>0.15",
        selected=stats(g),eligible_train=int(base.sum()),eligible_test=len(test),
        test_exact_count=None,test_bound=[0,len(test)],test_projections=projections,
        characteristics=distributions,
        quantiles_0_10_25_50_75_90_100={k:quant(g[k]) for k in
            ("price","A","discount","pred","e")},
        folds={str(f):stats(h) for f,h in g.groupby("fold")},
        bootstrap95_conditional=dict(zip(("mae","mean_residual","median_residual"),ci)),
        potential=dict(perfect_global_upper=float(abs(e).sum()/len(d)),
            perfect_segment_upper=base_loss,median_shift=median,
            clipped_in_sample_mae=shifted_loss,segment_gain=base_loss-shifted_loss,
            global_gain=(base_loss-shifted_loss)*len(g)/len(d)),
        selection=selection,seconds=time.perf_counter()-start)
    (OUT/"results.json").write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf8")
    print(json.dumps({k:result[k] for k in ("selected","eligible_train","eligible_test",
        "test_projections","potential","selection","seconds")},indent=2,ensure_ascii=False))
if __name__=="__main__": main()
