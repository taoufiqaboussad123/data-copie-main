"""Profils conditionnels descriptifs, sans modèle ajusté."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
OUT=Path(__file__).resolve().parent; ROOT=OUT.parents[1]
def main():
    path=ROOT/'data/train.csv'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
    d=pd.read_csv(path,usecols=['id','discount','price_firm','reg_year','km'])
    with np.load(ROOT/'research/campagne_p45/oof_aligned.npz',allow_pickle=False) as z:
        assert np.array_equal(z['id'],d.id.to_numpy(dtype=str)); fold=z['fold'].copy(); s11=z['adaptive'].copy()
    s12=np.full(len(d),np.nan)
    for j in range(1,6):
        with np.load(ROOT/f'research/campagne_p83_ter/fold_{j}.npz',allow_pickle=False) as z:
            ix=z['idx']; assert np.array_equal(ix,np.flatnonzero(fold==j)); s12[ix]=z['T4']
    y=d.discount.to_numpy(float)
    mask=d.price_firm.eq(0).to_numpy() & d.reg_year.le(2011).to_numpy() & d.km.isna().to_numpy() & (y>.3)
    bins=np.digitize(s12,[.3,3,8,15]); out={}
    for b in range(5):
        m=mask & (bins==b); row={'n':int(m.sum()),'fold_n':[int((m&(fold==f)).sum()) for f in range(1,6)]}
        if m.sum():
            row.update(q=np.quantile(y[m],[.1,.25,.5,.75,.9]).tolist(),
                       median_res_s12=float(np.median(y[m]-s12[m])),
                       mae_s12=float(np.mean(abs(y[m]-s12[m]))),
                       mae_s11=float(np.mean(abs(y[m]-s11[m]))))
            row['peaks']=[]
            for width,offset in [(1.,0.),(2.,0.),(2.,1.),(3.,0.)]:
                edges=np.arange(offset-width,max(y.max(),30)+2*width,width)
                h,_=np.histogram(y[m],bins=edges)
                pk,pr=find_peaks(h,prominence=max(3,round(m.sum()*.05)))
                row['peaks'].append(dict(width=width,offset=offset,
                    peaks=[dict(center=float((edges[i]+edges[i+1])/2),n=int(h[i])) for i in pk]))
        out[str(b)]=row
    (OUT/'conditionnel.json').write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding='utf8')
    print(json.dumps(out,ensure_ascii=False))
if __name__=='__main__': main()
