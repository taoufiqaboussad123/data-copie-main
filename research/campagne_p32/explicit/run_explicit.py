"""Post-hoc explicit-price ablation with fixed nested selection rules."""
from pathlib import Path
import json, subprocess, sys, time
OUT=Path(__file__).resolve().parent; ROOT=OUT.parents[2]
sys.path.insert(0,str(ROOT))
if '--worker' not in sys.argv:
    used=json.loads((OUT.parent/'wall.json').read_text())['seconds']
    used+=json.loads((OUT.parent/'supplement_status.json').read_text())['seconds']
    remaining=1500-used-45
    t=time.perf_counter()
    with (OUT/'run.log').open('w',encoding='utf-8') as log:
        subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--worker'],
            stdout=log,stderr=subprocess.STDOUT,timeout=max(1,remaining),check=True)
    (OUT/'wall.json').write_text(json.dumps(dict(seconds=time.perf_counter()-t,remaining_at_start=remaining)))
else:
    from research.campagne_p32 import run as r
    original=r.features
    def expanded(tr,q,seed):
        a,b=original(tr,q,seed)
        for x in (a,b):
            import numpy as np
            x['log_net_estime']=np.log(x.price_mad)-x.aux_A-x.aux_B
            x['log_marche_estime']=np.log1p(x.price_mad)-x.market_log_price_gap_oof
        return a,b
    r.features=expanded; r.OUT=OUT
    assert not (OUT/'pilot.json').exists()
    r.write('pilot.json',dict(go=True,configs=[[6,.05,10],[4,.05,5]],use_residual=False,
        source='P32 pilot.json; cost allowance based on previous run, no external selection'))
    d=r.pd.read_csv(r.DATA/'train.csv'); assert r.sha(r.DATA/'train.csv')==r.economic.TRAIN_SHA
    r.full(d)
