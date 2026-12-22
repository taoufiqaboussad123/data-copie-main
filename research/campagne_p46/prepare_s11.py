"""Prépare S11 après confirmation, sans envoi."""
from .run import OUT, ROOT, adaptive
from kit.check_submission import check
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assert json.loads((OUT/'results.json').read_text(encoding='utf8'))['confirmed']
    output=ROOT/'submissions/submission11_adaptive_geo.csv'
    manifest=OUT/'submission11_manifest.json'
    if output.exists() or manifest.exists():
        raise FileExistsError('Archive S11 existante')
    ref=ROOT/'submissions/submission9_blend_p26.csv'
    previous=json.loads((ROOT/'research/submission9/manifest.json').read_text(encoding='utf8'))
    assert sha(ref)==previous['sha256']['submissions/submission9_blend_p26.csv']
    for name in ('data/train.csv','data/test.csv'):
        assert sha(ROOT/name)==previous['sha256'][name]
    read=lambda path:pd.read_csv(path,usecols=lambda c:c!='n_messages')
    train,query=read(ROOT/'data/train.csv'),read(ROOT/'data/test.csv')
    s9=pd.read_csv(ref,float_precision='round_trip')
    assert len(query)==3000 and query.id.is_unique and np.array_equal(query.id,s9.id)
    with threadpool_limits(limits=1):
        pred=adaptive(train,query,s9.discount.to_numpy(float))
    assert np.isfinite(pred).all() and np.all((pred>=0)&(pred<=100))
    assert np.array_equal(pred[query.price_firm.eq(1)],s9.discount.to_numpy()[query.price_firm.eq(1)])
    with output.open('x',encoding='utf8',newline='') as f:
        pd.DataFrame(dict(id=query.id,discount=pred)).to_csv(f,index=False)
    check(output)
    reread=pd.read_csv(output,float_precision='round_trip')
    assert np.array_equal(reread.id,query.id) and np.array_equal(reread.discount,pred)
    paths=[output,ref,ROOT/'data/train.csv',ROOT/'data/test.csv',OUT/'run.py',
           OUT/'prepare_s11.py',OUT/'results.json']
    manifest.write_text(json.dumps(dict(recipe='S9 full fit + P45 adaptive correction',
        rows=len(pred),radius_degrees=.04,max_neighbors=20,shrinkage=5,scale=.5,
        sha256={p.relative_to(ROOT).as_posix():sha(p) for p in paths}),indent=2),encoding='utf8')


if __name__=='__main__': main()
