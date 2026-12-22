"""Contrôle des sorties du pilote, sans entraînement."""
from cpu_limit import limit_to_half
limit_to_half()
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
P=HERE/'pilot_fold1'


def main():
    result=json.loads((P/'results.json').read_text(encoding='utf8'))
    for name,sha in result['source_sha256'].items():
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==sha, name
    d=pd.read_csv(ROOT/'data/train.csv',usecols=['id','discount'],dtype={'id':str})
    with np.load(P/'predictions.npz',allow_pickle=False) as z:
        idx,pred,base=z['idx'],z['pred'],z['s11']
    with np.load(ROOT/'research/campagne_p45/oof_aligned.npz',allow_pickle=False) as z:
        assert np.array_equal(d.id.to_numpy(),z['id'])
        assert np.array_equal(idx,np.flatnonzero(z['fold']==1))
        assert np.array_equal(base,z['adaptive'][idx])
    assert np.isfinite(pred).all() and ((pred>=0)&(pred<=100)).all()
    y=d.discount.to_numpy(float)[idx]
    assert abs(abs(y-pred).mean()-result['segments']['all']['model_mae'])<1e-10
    h=json.loads((P/'inner_history.json').read_text()); best=min(h,key=lambda x:x['inner_mae'])
    audit=dict(predictions_verified=True,outer_rows=len(idx),best_epoch=best['epoch'],
        best_inner=best,last_inner=h[-1],cpu_seconds=result['cpu_seconds'],wall_seconds=result['seconds'],
        average_cores=result['cpu_seconds']/result['seconds'],peak_ram_mib=result['peak_ram_bytes']/2**20,
        cpu_affinity_limit=result['cpu_affinity_limit'],torch_version=result['torch_version'])
    (P/'audit.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf8')
    packages=sorted((x.metadata['Name'],x.version) for x in metadata.distributions())
    (HERE/'requirements_cpu.txt').write_text(''.join(f'{n}=={v}\n' for n,v in packages),encoding='utf8')
    print(json.dumps(audit))

if __name__=='__main__': main()
