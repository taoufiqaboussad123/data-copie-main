"""Read-only prediction comparison for Kaggle submissions 5 and 6."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
P5=ROOT/"submissions/submission5_decote_net_20261213.csv"
P10=ROOT/"submissions/submission_p10_rank2_decote_net_20261214.csv"
TEST=ROOT/"data/test.csv"
TRAIN=ROOT/"data/train.csv"
META=ROOT/"research/campagne_p10/submission_p10_rank2_metadata.json"
MANIFEST=ROOT/"models/references/kaggle_submission5_decote_net_20261214/reference_manifest.json"


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    m=json.loads(META.read_text(encoding="utf-8")); manifest=json.loads(MANIFEST.read_text(encoding="utf-8"))
    five=pd.read_csv(P5); p10=pd.read_csv(P10); test=pd.read_csv(TEST); train=pd.read_csv(TRAIN)
    if list(five.columns)!=["id","discount"] or list(p10.columns)!=["id","discount"]:
        raise ValueError("Unexpected submission CSV columns")
    if five.id.duplicated().any() or p10.id.duplicated().any(): raise ValueError("Duplicate submission IDs")
    joined=five.merge(p10,on="id",how="outer",validate="one_to_one",suffixes=("_p5","_p10"),indicator=True)
    if not joined._merge.eq("both").all(): raise ValueError("Submission ID sets differ")
    joined=joined.drop(columns="_merge").merge(test,on="id",how="left",validate="one_to_one")
    if joined.id.isna().any(): raise ValueError("An ID is absent from official test data")
    p=joined.discount_p5.to_numpy(float); q=joined.discount_p10.to_numpy(float)
    delta=q-p; ad=np.abs(delta); exact=delta==0.
    joined["delta_p10_minus_p5"]=delta; joined["abs_delta"]=ad; joined["exact_equal"]=exact

    tm=train.copy();
    cell_counts=tm.groupby([tm.make.astype(str),tm.model.astype(str),tm.reg_year],dropna=False).size()
    c=np.array([cell_counts.get((str(a),str(b),y),0) for a,b,y in
        zip(joined.make.astype(str),joined.model.astype(str),joined.reg_year)])
    joined["model_year_count_train"]=c
    joined["model_year_frequency"]=np.select([c==0,c<5],["absent","rare_1_4"],default="frequent_5plus")
    joined["km_status"]=np.where(joined.km.isna(),"missing","observed")
    joined["year_group"]=np.where(joined.reg_year<=2011,"old_le_2011","recent_gt_2011")

    groups={"all":np.ones(len(joined),bool),"price_firm":joined.price_firm.astype(str).to_numpy(),
        "seller_type":joined.seller_type.astype(str).to_numpy(),"km_status":joined.km_status.to_numpy(),
        "year_group":joined.year_group.to_numpy(),"model_year_frequency":joined.model_year_frequency.to_numpy()}
    seg=[]
    def add(name,mask):
        d=delta[mask]; a=np.abs(d); n=int(mask.sum())
        seg.append({"segment":name,"n":n,"exact_equal_n":int(np.sum(d==0)),
            "exact_equal_pct":float(np.mean(d==0)*100),"mean_p5":float(np.mean(p[mask])),
            "mean_p10":float(np.mean(q[mask])),"mean_signed_delta_p10_minus_p5":float(np.mean(d)),
            "median_signed_delta_p10_minus_p5":float(np.median(d)),
            "mean_abs_difference":float(np.mean(a)),"median_abs_difference":float(np.median(a)),
            "max_abs_difference":float(np.max(a))})
    add("all",np.ones(len(joined),bool))
    for col,values in groups.items():
        if col=="all": continue
        if isinstance(values,np.ndarray) and values.dtype==bool: continue
        for v in sorted(pd.unique(values).tolist()): add(f"{col}={v}",values==v)
    for name,mask in {
        "negotiable_dealer":(joined.price_firm.eq(0)&joined.seller_type.eq("dealer")).to_numpy(),
        "negotiable_private":(joined.price_firm.eq(0)&joined.seller_type.eq("private")).to_numpy(),
        "negotiable_km_missing":(joined.price_firm.eq(0)&joined.km.isna()).to_numpy(),
        "dealer_km_missing":(joined.seller_type.eq("dealer")&joined.km.isna()).to_numpy(),
        "private_km_missing":(joined.seller_type.eq("private")&joined.km.isna()).to_numpy(),
    }.items(): add(name,mask)
    segment_df=pd.DataFrame(seg)

    p5_hash=sha(P5); p10_hash=sha(P10)
    rank_src=(ROOT/"research/campagne_p10/run_rank2_screen.py").read_text(encoding="utf-8")
    fit_src=(ROOT/"research/campagne_p10/prepare_rank2_submission.py").read_text(encoding="utf-8")
    rank_src_path=ROOT/"research/campagne_p10/run_rank2_screen.py"
    fit_src_path=ROOT/"research/campagne_p10/prepare_rank2_submission.py"
    provenance={"metadata_candidate":m.get("candidate"),"metadata_rank":m.get("factorization",{}).get("rank"),
        "metadata_csv_path_matches":m.get("submission",{}).get("path")==str(P10.relative_to(ROOT)).replace("\\","/"),
        "metadata_csv_sha_matches":m.get("submission",{}).get("sha256")==p10_hash,
        "metadata_train_sha_matches":m.get("data",{}).get("train_sha256")==sha(TRAIN),
        "metadata_test_sha_matches":m.get("data",{}).get("test_sha256")==sha(TEST),
        "rank2_screen_source_declares_rank2":"RANK=2" in rank_src and "fit_factors" in rank_src,
        "full_fit_imports_rank2_factorized_aux":"ridge_factorized" in fit_src and "from research.campagne_p10.run_rank2_screen" in fit_src,
        "full_fit_calls_rank2_factorized_aux":"ridge_factorized(" in fit_src,
        "rank2_screen_source_sha256":sha(rank_src_path),"full_fit_script_sha256":sha(fit_src_path),
        "p5_sha_matches_frozen_manifest":manifest["artifacts"]["submission_csv"]["sha256"]==p5_hash,
        "kaggle_submission_reference":m.get("kaggle_submission",{}).get("reference")}
    global_metrics={"p5_rows":len(five),"p10_rows":len(p10),"same_id_set":True,
        "same_row_order":bool(np.array_equal(five.id.to_numpy(),p10.id.to_numpy())),
        "exactly_identical_predictions_n":int(exact.sum()),"exactly_identical_predictions_pct":float(exact.mean()*100),
        "mean_abs_difference":float(ad.mean()),"median_abs_difference":float(np.median(ad)),
        "max_abs_difference":float(ad.max()),"mean_signed_delta_p10_minus_p5":float(delta.mean()),
        "median_signed_delta_p10_minus_p5":float(np.median(delta)),
        "correlation":float(np.corrcoef(p,q)[0,1]),"p5_mean":float(p.mean()),"p10_mean":float(q.mean()),
        "p5_sha256":p5_hash,"p10_sha256":p10_hash,
        "scores_reported_by_user":{"submission5":3.07324,"submission6":3.07324}}
    report={"global":global_metrics,"provenance":provenance}
    (ROOT/"research/campagne_p10/submission5_vs_submission6_comparison.json").write_text(
        json.dumps(report,indent=2),encoding="utf-8")
    segment_df.to_csv(ROOT/"research/campagne_p10/submission5_vs_submission6_segments.csv",index=False,
                      float_format="%.10f")
    print(json.dumps(report,indent=2))
    print("SEGMENTS")
    print(segment_df.to_string(index=False))
    assert all(v for k,v in provenance.items() if k not in ("kaggle_submission_reference",))

if __name__=="__main__": main()
