from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from research.campagne_p25bis.stats import summarize
ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent
def main():
    d=pd.read_csv(ROOT/'data/train.csv'); n=len(d)
    names=('s8','selected')
    p={k:np.full(n,np.nan) for k in names}; fold=np.zeros(n,int); rare=np.zeros(n,bool)
    for f,(it,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1):
        with np.load(OUT/f'final_fold_{f}.npz',allow_pickle=False) as z:
            assert np.array_equal(z['idx'],iv); fold[iv]=f
            for k in names: p[k][iv]=z[k]
        counts=d.iloc[it].groupby(['make','model']).size()
        rare[iv]=counts.reindex(pd.MultiIndex.from_frame(d.iloc[iv][['make','model']]),fill_value=0).to_numpy()<=5
    report,segments=summarize(d,fold,p,250320)
    with np.load(OUT/'fold_1.npz',allow_pickle=False) as z:
        ix=z['idx']; yy=d.discount.to_numpy(float)[ix]
        report['first_fold_fixed_alpha_mae']={str(a):float(abs(yy-z[k]).mean()) for a,k in
            [(0.5,'alpha05'),(1.5,'alpha15'),(5,'alpha5'),(15,'alpha15hi')]}
    info=json.loads((OUT/'run_info.json').read_text())
    report['auxiliary_mean']={str(a):{k:float(np.mean([v['auxiliary'][str(a)][k] for v in info['records']]))
      for k in ('log_net_mae','A_mean_abs_change','B_mean_abs_change')} for a in (1.5,0.5,5.,15.)}
    extra=[]
    for k in names:
        m=rare
        extra.append(dict(segment='rare_model',n=int(m.sum()),model=k,mae=float(abs(d.discount.to_numpy()[m]-p[k][m]).mean()),
          gain_vs_s8=float((abs(d.discount.to_numpy()[m]-p['s8'][m])-abs(d.discount.to_numpy()[m]-p[k][m])).mean())))
    segments=pd.concat([segments,pd.DataFrame(extra)],ignore_index=True)
    segments.to_csv(OUT/'segments.csv',index=False)
    np.savez_compressed(OUT/'oof_aligned.npz',idx=np.arange(n),fold=fold,**p)
    (OUT/'results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report['contrasts'],indent=2))
if __name__=='__main__': main()
