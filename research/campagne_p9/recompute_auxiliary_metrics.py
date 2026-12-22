"""Recompute common-scale held-out auxiliary diagnostics from saved P9 OOF output."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
path=OUT/"lambda_oof_predictions.npz"
with np.load(path) as z:
    data={k:z[k].copy() for k in z.files}
train=pd.read_csv(ROOT/"data/train.csv")
idx=data["idx"].astype(int)
df=train.iloc[idx]
p=df.price_mad.to_numpy(float)
p=np.where(p<1000,p*1000,p)
logp=np.log(p)
logret=np.log1p(-df.discount.to_numpy(float)/100.)
truth_net=logp+logret

# Existing decote.ridge returns exp(predicted log-price) as its third object.
data["aux_z_1.0"]=np.log(np.maximum(data["aux_z_1.0"],1e-12))
rows=[]
for lam in (1.0,1.5,2.0,3.0):
    zp=data[f"aux_z_{lam}"]
    ztrue=logp+lam*logret
    pred_net=logp+(zp-logp)/lam
    rows.append({"lambda":lam,"mae_aux_zlambda":float(np.mean(np.abs(ztrue-zp))),
        "rmse_aux_zlambda":float(np.sqrt(np.mean((ztrue-zp)**2))),
        "correlation_aux_zlambda":float(np.corrcoef(ztrue,zp)[0,1]),
        "mae_reconstructed_log_net":float(np.mean(np.abs(truth_net-pred_net))),
        "rmse_reconstructed_log_net":float(np.sqrt(np.mean((truth_net-pred_net)**2))),
        "correlation_reconstructed_log_net":float(np.corrcoef(truth_net,pred_net)[0,1])})
np.savez_compressed(path,**data)
pd.DataFrame(rows).to_csv(OUT/"lambda_auxiliary_metrics.csv",index=False,float_format="%.8f")
print(pd.DataFrame(rows).to_string(index=False))
