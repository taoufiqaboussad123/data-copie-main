"""Price-only audit of P19's fold-specific matched-stratum support; no targets used."""
from pathlib import Path
import numpy as np,pandas as pd
from research.campagne_01 import validation as val,decote as dec

OUT=Path(__file__).resolve().parent
val.protocols["p9_lambda"]=(947123,False)
keys=["make","model","reg_year","engine_l","fuel","gearbox"]
rows=[]
for fold,(itr,iva) in enumerate(val.partitions("p9_lambda"),1):
    tr,va=val.T.iloc[itr],val.T.iloc[iva]
    z=dec.normalized(tr,"deux").copy();z["miss"]=tr.km.isna().to_numpy()
    z["lp"]=np.log(z.price_mad.to_numpy(float))
    g=z.groupby(keys+["miss"],dropna=False).lp.agg(["median","size"]).unstack("miss")
    if True not in g["size"] or False not in g["size"]:
        rows.append({"fold":fold,"groups":0});continue
    g=g.dropna(subset=[("median",True),("median",False),("size",True),("size",False)])
    ok=(g[("size",True)]>=2)&(g[("size",False)]>=3)
    q=g.loc[ok]
    delta=q[("median",True)]-q[("median",False)]
    w=2*q[("size",True)]*q[("size",False)]/(q[("size",True)]+q[("size",False)])
    vg=dec.normalized(va,"deux").copy();vg["miss"]=va.km.isna().to_numpy()
    vkeys=[tuple("__NA__" if pd.isna(v) else str(v) for v in row)
           for row in vg[keys].itertuples(index=False,name=None)]
    qidx=[tuple("__NA__" if pd.isna(v) else str(v) for v in k) for k in q.index.to_list()]
    groups_train=set(qidx)
    covered=int(sum((bool(m) and key in groups_train) for m,key in zip(vg.miss,vkeys)))
    miss_count=int(vg.miss.sum())
    rows.append({"fold":fold,"core_strata_with_both_statuses":int(len(g)),
        "strata_meeting_min_counts":int(ok.sum()),"training_missing_rows_in_supported_strata":int(q[("size",True)].sum()),
        "training_known_rows_in_supported_strata":int(q[("size",False)].sum()),
        "supported_stratum_delta_log_median":float(delta.median()),
        "supported_stratum_delta_log_weighted":float(np.average(delta,weights=w)),
        "supported_stratum_delta_pct_weighted":float(100*np.expm1(np.average(delta,weights=w))),
        "validation_missing_rows":miss_count,"validation_missing_covered_at_core_level":covered,
        "validation_missing_coverage_core":float(covered/max(1,miss_count))})
pd.DataFrame(rows).to_csv(OUT/"p19_matched_support_diagnostics.csv",index=False,float_format="%.8f")
print(pd.DataFrame(rows).to_string(index=False))
