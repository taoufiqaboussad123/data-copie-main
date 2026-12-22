"""Fixed depth-8 control from preregistered grid; never selects on outer scores."""
from pathlib import Path
import json, subprocess, sys, time
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parents[1]))
if '--worker' not in sys.argv:
    spent=json.loads((OUT/'wall.json').read_text())['seconds']
    remaining=1500-spent-30  # reserve startup and initial failed launch
    if remaining<300:
        (OUT/'supplement_status.json').write_text(json.dumps(dict(status='skipped_budget',remaining=remaining)))
        raise SystemExit(0)
    t=time.perf_counter()
    with (OUT/'supplement.log').open('w',encoding='utf-8') as log:
        subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--worker'],
                       stdout=log,stderr=subprocess.STDOUT,timeout=remaining,check=True)
    (OUT/'supplement_status.json').write_text(json.dumps(dict(status='complete',seconds=time.perf_counter()-t)))
else:
    from research.campagne_p32.run import *
    assert not list(OUT.glob('depth8_fold_*.npz'))
    d=pd.read_csv(DATA/'train.csv'); assert sha(DATA/'train.csv')==economic.TRAIN_SHA
    for f,(it,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1):
        tr=d.iloc[it]; q=d.iloc[iv].copy(); q['discount']=np.nan
        a,b=features(tr,q,320000+f)
        p=cat(a,b,tr.discount.to_numpy(float),q.price_firm.to_numpy()==1,
              tr.price_firm.to_numpy()==0,(8,.03,10),320000+f,'native')
        np.savez_compressed(OUT/f'depth8_fold_{f}.npz',idx=iv,pred=p)
        print('fold',f,'complete',flush=True)
