"""Analyse des prédictions P50 archivées, sans réentraînement."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .run import ROOT, price

out = Path(__file__).resolve().parent
d = pd.read_csv(ROOT / 'data/train.csv', usecols=lambda c: c != 'n_messages')
with np.load(out / 'oof_aligned.npz', allow_pickle=False) as z:
    assert np.array_equal(z['id'], d.id.to_numpy(dtype=str))
    y = d.discount.to_numpy(float)
    truth = np.log(price(d) * (1-y/100))
    old = 2026 - d.reg_year >= 12
    masks = {'tous': np.ones(len(d), bool), 'negociable': d.price_firm.eq(0),
             'km_absent': d.km.isna(), 'ancien_12_ans': old,
             'ancien_negociable_km_absent': old & d.price_firm.eq(0) & d.km.isna(),
             'professionnel': d.seller_type.eq('dealer'), 'particulier': d.seller_type.eq('private')}
    result = {}
    for label, mask in masks.items():
        m = np.asarray(mask, bool)
        if not m.any(): continue
        result[label] = {'n': int(m.sum()), 's11_mae': float(abs(y[m]-z['s11'][m]).mean()),
            'net_log_mae': {k: float(abs(truth[m]-z['net_'+k][m]).mean()) for k in ('base','trigrams','terms','technical')},
            'adjusted_gain': {k: float((abs(y[m]-z['s11'][m])-abs(y[m]-z['adjusted_'+k][m])).mean())
                              for k in ('trigrams','terms','technical')}}
(out / 'segments.json').write_text(json.dumps(result, indent=2), encoding='utf8')
