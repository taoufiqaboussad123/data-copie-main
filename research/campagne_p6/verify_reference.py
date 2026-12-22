"""Reproduce one P6 screen reference fold with the frozen P3 comparator."""
from pathlib import Path
import json, time
import numpy as np
from research.campagne_01 import validation as val, decote as dec, temoin

OUT=Path(__file__).resolve().parent
SEED=424242
name="p6_verify"
val.protocols[name]=(SEED,False)
itr,iva=val.partitions(name)[0]
orig=val.T.loc[iva,"discount"].copy(); yback=val.Y
val.Y=temoin.Y=dec.Y=yback.copy()
val.T.loc[iva,"discount"]=np.nan; val.Y[iva]=np.nan
try:
    start=time.perf_counter()
    frozen=temoin.compare(name,1,itr,iva,dec.ridge,dec.arms)["decote_net"]
    elapsed=time.perf_counter()-start
    with np.load(OUT/"screen_seller_volatility_predictions.npz") as z:
        idx=z["idx"]; loc=np.isin(idx,iva); stored_idx=idx[loc]; stored=z["baseline"][loc]
        order=np.argsort(stored_idx)
        assert np.array_equal(stored_idx[order],iva)
        maxdiff=float(np.max(np.abs(stored[order]-frozen)))
        assert maxdiff<1e-10
    result={"screen_seed":SEED,"fold":1,"frozen_comparator":"temoin.compare(dec.ridge, dec.arms)['decote_net']",
        "max_abs_prediction_difference":maxdiff,"elapsed_seconds":elapsed,
        "external_targets_masked":True,"reserved_seeds_used":[]}
    (OUT/"baseline_parity.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(result)
finally:
    val.T.loc[iva,"discount"]=orig
    val.Y=temoin.Y=dec.Y=yback
