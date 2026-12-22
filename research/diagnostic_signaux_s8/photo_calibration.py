"""Exploratory check of photo-count sign signal on two archived OOF recipes.

Secondary calibration is not strictly nested with the archived base fits.
It cannot establish a deployable gain without rebuilding the base per fold.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import QuantileRegressor

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent

def main():
    d=pd.read_csv(ROOT/'data/train.csv'); y=d.discount.to_numpy(float)
    with np.load(ROOT/'research/campagne_p21/p21a_fixed_oof.npz') as z:
        p8=z['A_D_50_50'].copy(); f8=z['fold'].copy(); assert np.array_equal(z['idx'],np.arange(len(d)))
    with np.load(ROOT/'research/campagne_p9/lambda12_oof_predictions.npz') as z:
        order=np.argsort(z['idx']); assert np.array_equal(z['idx'][order],np.arange(len(d)))
        p5=z['lambda1'][order].copy(); f12=z['fold'][order].copy()
    with np.load(ROOT/'research/campagne_p10/rank2_full_oof_predictions.npz') as z:
        order=np.argsort(z['idx']); assert np.array_equal(z['idx'][order],np.arange(len(d)))
        assert np.array_equal(z['fold'][order],f12)
        p12=(p5+z['rank2'][order])/2
    neg=d.price_firm.eq(0).to_numpy(); dealer=d.seller_type.eq('dealer').to_numpy(float)
    miss=d.km.isna().to_numpy(float); old=d.reg_year.le(2011).to_numpy(float)
    photo=d.n_photos.to_numpy(float)/10
    report={}
    for name,p,fold in [('S8',p8,f8),('P12',p12,f12)]:
        # Fixed spline controls for base prediction and major regimes.
        cols=[p/10,dealer,miss,old,dealer*miss,dealer*old,miss*old]
        for knot in [.3,1.5,4,8,12,20]:
            h=np.maximum(0,p-knot)/10
            cols += [h,h*dealer,h*miss]
        control=np.column_stack(cols)
        photo_x=np.column_stack([control,photo,photo*dealer,photo*miss,photo*old])
        preds=[]
        for x in [control,photo_x]:
            pred=p.copy()
            for f in np.unique(fold):
                tr=(fold!=f)&neg; va=(fold==f)&neg
                model=QuantileRegressor(quantile=.5,alpha=.01,solver='highs').fit(x[tr],y[tr]-p[tr])
                pred[va]=np.maximum(0,p[va]+model.predict(x[va]))
            preds.append(pred)
        ctrl,ph=preds
        gains=abs(y-ctrl)-abs(y-ph)
        report[name]={'raw_mae':float(abs(y-p).mean()),'control_mae':float(abs(y-ctrl).mean()),
            'photo_mae':float(abs(y-ph).mean()),'photo_gain_vs_control':float(gains.mean()),
            'photo_gain_vs_raw':float((abs(y-p)-abs(y-ph)).mean()),
            'fold_gains_vs_control':[float(gains[fold==f].mean()) for f in np.unique(fold)]}
    report['scope']='Exploratory only; base OOF predictions are not nested for this calibration.'
    (OUT/'photo_calibration.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__=='__main__': main()
