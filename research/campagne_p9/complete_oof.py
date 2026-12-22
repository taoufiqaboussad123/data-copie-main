"""Complete only lambda=1 and lambda=2 on development folds 3-5."""
from pathlib import Path
import json,time
import numpy as np
from research.campagne_01 import validation as val,decote as dec,temoin
from research.campagne_p9.run_lambda_screen import run_candidate,SEED

OUT=Path(__file__).resolve().parent
PARTIAL=OUT/"lambda12_oof_predictions.npz"
SOURCE=OUT/"lambda_oof_predictions.npz"
val.protocols["p9_lambda"]=(SEED,False)


def load_existing():
    if PARTIAL.exists():
        with np.load(PARTIAL) as z:return {k:z[k].copy() for k in z.files}
    with np.load(SOURCE) as z:
        mask=np.isin(z["fold"],[1,2])
        return {"idx":z["idx"][mask].copy(),"fold":z["fold"][mask].copy(),
            "lambda1":z["1.0"][mask].copy(),"lambda2":z["2.0"][mask].copy()}


def main():
    data=load_existing()
    done=set(data["fold"].tolist())
    start=time.perf_counter()
    for fold,(itr,iva) in enumerate(val.partitions("p9_lambda"),1):
        if fold<3 or fold in done:continue
        original=val.T.loc[iva,"discount"].copy(); yback=val.Y.copy()
        val.Y=dec.Y=temoin.Y=yback.copy()
        val.T.loc[iva,"discount"]=np.nan;val.Y[iva]=np.nan
        try:
            tr,va=val.T.iloc[itr],val.T.iloc[iva]
            t0=time.perf_counter();p1,_=run_candidate(tr,va,itr,fold,SEED,False,1.0)
            t1=time.perf_counter()-t0
            t0=time.perf_counter();p2,_=run_candidate(tr,va,itr,fold,SEED,False,2.0)
            t2=time.perf_counter()-t0
            fold_result={"idx":np.asarray(iva,int),"fold":np.full(len(iva),fold,int),
                         "lambda1":p1,"lambda2":p2}
            for key,value in fold_result.items():
                data[key]=np.concatenate([data[key],value])
            done.add(fold)
            np.savez_compressed(PARTIAL,**data)
            truth=original.to_numpy(float)
            print({"fold":fold,"n":len(iva),"mae_lambda1":float(np.mean(np.abs(truth-p1))),
                "mae_lambda2":float(np.mean(np.abs(truth-p2))),
                "gain_lambda2":float(np.mean(np.abs(truth-p1))-np.mean(np.abs(truth-p2))),
                "seconds_lambda1":t1,"seconds_lambda2":t2,
                "elapsed_total":time.perf_counter()-start},flush=True)
        finally:
            val.T.loc[iva,"discount"]=original
            val.Y=dec.Y=temoin.Y=yback
    assert done=={1,2,3,4,5},done
    z=np.load(PARTIAL)
    assert len(np.unique(z["idx"]))==5000 and len(z["idx"])==5000
    meta={"completed_development_folds":[1,2,3,4,5],"seed":SEED,
        "newly_computed_folds":[3,4,5],"lambdas_only":[1.0,2.0],
        "reused_existing_folds":[1,2],"reserved_partitions_used":[],
        "outer_folds_shared":True,"nested_auxiliary_predictions":True,
        "lambda_untuned":True,"external_data":False,"pretrained_models":False,
        "submission_modified":False,"rows":5000}
    (OUT/"full_oof_completion.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print("Completed all five development folds; reserved folds untouched.",flush=True)


if __name__=="__main__":main()
