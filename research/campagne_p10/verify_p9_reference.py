"""Verify saved P9 lambda=1 OOF predictions against the frozen comparator."""
from pathlib import Path
import json
import numpy as np
from research.campagne_01 import validation as val,decote as dec,temoin

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
SEED=947123
name="p9_lambda"
val.protocols[name]=(SEED,False)
with np.load(ROOT/"research/campagne_p9/lambda12_oof_predictions.npz") as z:
    ref={int(i):(int(f),float(p)) for i,f,p in zip(z["idx"],z["fold"],z["lambda1"])}
rows=[]
for fold,(itr,iva) in enumerate(val.partitions(name),1):
    assert all(ref[int(i)][0]==fold for i in iva)
    expected=np.array([ref[int(i)][1] for i in iva])
    original=val.T.loc[iva,"discount"].copy();yback=val.Y.copy()
    val.Y=dec.Y=temoin.Y=yback.copy()
    val.T.loc[iva,"discount"]=np.nan;val.Y[iva]=np.nan
    try:
        p=temoin.compare(name,fold,itr,iva,dec.ridge,dec.arms)["decote_net"]
        diff=float(np.max(np.abs(expected-p)))
        assert diff<1e-9,diff
        rows.append({"fold":fold,"max_abs_difference":diff,"n":len(iva)})
        print(rows[-1],flush=True)
    finally:
        val.T.loc[iva,"discount"]=original
        val.Y=dec.Y=temoin.Y=yback
result={"reference":"P9 full OOF lambda=1","comparator":"frozen current decote_net",
    "protocol_seed":SEED,"folds":rows,"all_parity_checks_passed":True,
    "reserved_seeds_used":[]}
(OUT/"baseline_parity_p9.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
