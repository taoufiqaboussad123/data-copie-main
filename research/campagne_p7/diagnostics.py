"""Read-only P7 review of archived OOF predictions and official train data."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
CAM=ROOT/"research/campagne_01"
OUT=Path(__file__).resolve().parent

ARCHIVES={
    "strict":("brut","strict"),
    "historique_residual":("brut","historique"),
    "decote_affiche":("decote","decote_affiche"),
    "decote_net":("decote","decote_net"),
    "prix_affiche_aux":("decote","decote_affiche_prix"),
    "prix_net_aux":("decote","decote_net_prix"),
    "physique":("temoin","physique"),
    "net_normalise":("temoin","net_normalise"),
    "tx_base":("p2","tx_base"),
    "transaction":("p2","transaction"),
    "distribution":("p2","distribution"),
    "direct_net":("p2","direct"),
}


def load_oof(protocol,key):
    prefix,col=ARCHIVES[key]
    t=pd.read_csv(ROOT/"data/train.csv")
    pred=np.full(len(t),np.nan); seen=np.zeros(len(t),bool)
    for fold in range(1,6):
        path=CAM/f"{prefix}_{protocol}_{fold}.npz"
        with np.load(path) as z:
            idx=z["idx"].astype(int)
            assert not seen[idx].any()
            pred[idx]=z[col]
            seen[idx]=True
    assert seen.all() and np.isfinite(pred).all()
    return pred


def complementarity(protocol):
    t=pd.read_csv(ROOT/"data/train.csv")
    y=t.discount.to_numpy(float)
    preds={k:load_oof(protocol,k) for k in ARCHIVES if k not in ("prix_affiche_aux","prix_net_aux")}
    ref=preds["decote_net"]
    records=[]
    for name,p in preds.items():
        err=y-p
        records.append(dict(protocol=protocol,model=name,mae=float(np.mean(np.abs(err))),
            signed_bias=float(np.mean(err)),error_corr_vs_decote_net=float(pd.Series(err).corr(pd.Series(y-ref))),
            abs_error_corr_vs_decote_net=float(pd.Series(abs(err)).corr(pd.Series(abs(y-ref))))))
    blends=[]
    for name,p in preds.items():
        if name=="decote_net": continue
        best=(np.inf,None)
        for w in np.linspace(0,1,21):
            score=float(np.mean(np.abs(y-((1-w)*ref+w*p))))
            if score<best[0]: best=(score,float(w))
        e1=y-ref; e2=y-p
        blends.append(dict(protocol=protocol,alternative=name,
            mae_alternative=float(np.mean(np.abs(e2))),
            signed_error_corr=float(pd.Series(e1).corr(pd.Series(e2))),
            abs_error_corr=float(pd.Series(abs(e1)).corr(pd.Series(abs(e2)))),
            best_oof_blend_weight=float(best[1]),best_oof_blend_mae=float(best[0]),
            apparent_gain_vs_ref=float(np.mean(np.abs(e1))-best[0])))
    return records,blends


def descriptive_signals():
    t=pd.read_csv(ROOT/"data/train.csv")
    y=t.discount
    excluded={"id","discount","n_messages","seller_id"}
    numeric=[]
    for c in t.select_dtypes(include=np.number).columns:
        if c in excluded: continue
        x=t[c]
        valid=x.notna()
        rho=x[valid].corr(y[valid],method="spearman") if valid.sum()>5 else np.nan
        absent=t.loc[~valid,"discount"]
        present=t.loc[valid,"discount"]
        numeric.append(dict(feature=c,kind="numeric",missing_rate=float((~valid).mean()),
            unique=int(x.nunique(dropna=True)),spearman_discount=float(rho) if pd.notna(rho) else np.nan,
            median_discount_missing=float(absent.median()) if len(absent) else np.nan,
            median_discount_present=float(present.median()) if len(present) else np.nan))
    categorical=[]
    for c in t.select_dtypes(exclude=np.number).columns:
        if c in excluded: continue
        nuniq=t[c].nunique(dropna=False)
        if nuniq>50: continue
        g=t.groupby(c,dropna=False).discount.agg(["size","median","mean"])
        g=g[g["size"]>=50]
        categorical.append(dict(feature=c,kind="categorical",unique=int(nuniq),
            groups_n50=int(len(g)),min_group_median=float(g["median"].min()) if len(g) else np.nan,
            max_group_median=float(g["median"].max()) if len(g) else np.nan,
            largest_group_n=int(g["size"].max()) if len(g) else 0))
    return pd.DataFrame(numeric),pd.DataFrame(categorical),t


def main():
    records=[]; blends=[]
    for protocol in ("42","2025"):
        a,b=complementarity(protocol);records.extend(a);blends.extend(b)
    pd.DataFrame(records).to_csv(OUT/"archived_oof_models.csv",index=False,float_format="%.6f")
    pd.DataFrame(blends).to_csv(OUT/"archived_oof_blends.csv",index=False,float_format="%.6f")
    num,cat,t=descriptive_signals()
    test=pd.read_csv(ROOT/"data/test.csv")
    num.to_csv(OUT/"official_numeric_signal_screen.csv",index=False,float_format="%.6f")
    cat.to_csv(OUT/"official_category_signal_screen.csv",index=False,float_format="%.6f")
    summary={"official_train_rows":len(t),"target_mean":float(t.discount.mean()),
        "target_median":float(t.discount.median()),"target_zero_share":float((t.discount==0).mean()),
        "missing_n_messages_train":int(t.n_messages.isna().sum()),
        "n_messages_column_in_test":"n_messages" in test.columns,
        "missing_n_messages_test":int(test.n_messages.isna().sum()) if "n_messages" in test else None,
        "raw_description_available":False,"raw_images_available":False,
        "local_archive_protocols_used":[42,2025],"reserved_splits_read":[],
        "training_runs":0,"external_data":False,"pretrained_models":False}
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf8")
    print("Archived model metrics vs decote_net")
    print(pd.DataFrame(records).query("protocol=='42'").sort_values("mae").to_string(index=False))
    print("Exploratory blend upper bounds vs decote_net")
    print(pd.DataFrame(blends).query("protocol=='42'").sort_values("apparent_gain_vs_ref",ascending=False).head(8).to_string(index=False))
    print("Official category features")
    print(cat.sort_values("max_group_median",ascending=False).head(12).to_string(index=False))


if __name__=="__main__":main()
