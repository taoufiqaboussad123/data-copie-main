import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k] = '4' if k == 'OMP_NUM_THREADS' else '1'
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from research.campagne_p22 import run as p22
from model import Design, Distribution

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load():
    path = ROOT/'data/train.csv'
    assert sha(path) == p22.TRAIN_SHA
    info = json.loads((ROOT/'research/campagne_p22/run_info.json').read_text(encoding='utf-8'))
    assert info['train_sha256'] == p22.TRAIN_SHA and info['seed'] == 220319
    assert info['script_sha256'] == sha(ROOT/'research/campagne_p22/run.py')
    return pd.read_csv(path)

def matrices(tr, va, fold):
    q = va.copy(); q['discount'] = np.nan
    a, b, identity = p22.features(tr, q, fold)
    design = Design(tr, a)
    X, W = design.transform(tr, a); V, U = design.transform(q, b)
    assert all(np.isfinite(t).all() for t in (X, W, V, U))
    return design, X, W, V, U, identity

def nll(model, X, W, y, mode):
    m = Distribution(mode); m.params = model.params
    data = m.setup(X, W, y)
    return float(m.objective(m.params, data, penalty=False)[0])
