"""Resume P101 WITHOUT retraining validated completed folds.
Run from package root after restoring previous P92–P100 artifacts.
Example: python p101_work/resume.py --family jointfield
"""
import sys,os,argparse,importlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'p101_work'))
import pandas as pd,numpy as np
from concurrent.futures import ProcessPoolExecutor
FAMILIES=['latent','mnar','jointfield','anchorcal','quantfield','pitfield','targetfield']
SEEDS=[84471613,84471614]
def valid(fam,s,f):
    path=ROOT/f'p101_work/{fam}_{s}_{f}.csv'
    if not path.exists():return False
    try:
        a=pd.read_csv(path);r=pd.read_csv(ROOT/f'deliverables/P100/oof_{s}.csv').query('fold==@f').set_index('idx').loc[a.idx]
        return len(a)==len(r)==1000 and a.idx.is_unique and np.array_equal(a.y,r.y) and np.allclose(a.P100,r.P100) and np.isfinite(a.select_dtypes('number')).all().all()
    except (OSError,ValueError,KeyError,AssertionError):return False
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--family',choices=FAMILIES+['groupaudit','all'],required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    if a.family=='groupaudit':
        if not (ROOT/'p101_work/groupaudit_predictions.csv').exists():importlib.import_module('groupaudit').main()
    elif a.family=='all':
        import subprocess
        for fam in FAMILIES+['groupaudit']:
            subprocess.run([sys.executable,__file__,'--family',fam,'--workers',str(a.workers)],check=True)
    else:
        fam=a.family;mod=importlib.import_module(fam);jobs=[(s,f) for s in SEEDS for f in range(1,6) if not valid(fam,s,f)]
        print('remaining',fam,jobs,flush=True)
        if jobs:
            with ProcessPoolExecutor(max_workers=a.workers) as ex:list(ex.map(mod.run,jobs))
        else:print('all folds valid',flush=True)
