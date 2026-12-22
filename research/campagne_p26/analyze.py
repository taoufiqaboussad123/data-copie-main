"""P26 fixed mixtures only. No model fitting."""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from research.campagne_p25bis.stats import summarize

ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent
def main():
    def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
    train_sha=sha(ROOT/'data/train.csv')
    for path in ('research/campagne_p22/run_info.json','research/campagne_p25/run_info.json',
                 'research/campagne_p25bis/run_info.json'):
        assert json.loads((ROOT/path).read_text(encoding='utf-8'))['train_sha256']==train_sha
    d=pd.read_csv(ROOT/'data/train.csv'); n=len(d)
    s8=np.full(n,np.nan); p22=s8.copy(); p25=s8.copy(); bis=s8.copy(); fold=np.zeros(n,int)
    have_bis=(ROOT/'research/campagne_p25bis/run_info.json').exists()
    for f,(_,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1):
        fold[iv]=f
        with np.load(ROOT/f'research/campagne_p22/fold_{f}.npz',allow_pickle=False) as z:
            assert np.array_equal(z['idx'],iv); s8[iv]=z['s8']; p22[iv]=z['shared']
        with np.load(ROOT/f'research/campagne_p25/fold_{f}.npz',allow_pickle=False) as z:
            assert np.array_equal(z['idx'],iv) and np.array_equal(z['s8'],s8[iv]); p25[iv]=z['optimized']
        if have_bis:
            with np.load(ROOT/f'research/campagne_p25bis/final_fold_{f}.npz',allow_pickle=False) as z:
                assert np.array_equal(z['idx'],iv) and np.array_equal(z['s8'],s8[iv]); bis[iv]=z['selected']
    p={'s8':s8,'s8_p22':.5*s8+.5*p22,'s8_p25':.5*s8+.5*p25,
       's8_p22_p25':.5*s8+.25*p22+.25*p25,'equal':(s8+p22+p25)/3}
    if have_bis: p['s8_p22_p25bis']=.5*s8+.25*p22+.25*bis
    report,segments=summarize(d,fold,p,260320)
    y=d.discount.to_numpy(float)
    components={'s8':s8,'p22_shared':p22,'p25_optimized':p25}
    if have_bis: components['p25bis_selected']=bis
    from research.campagne_p25bis.stats import correlation
    report['component_residual_correlations']={a:{b:correlation(y-x,y-z) for b,z in components.items()}
                                             for a,x in components.items()}
    report['p25bis_available']=have_bis
    report['status']='exploratoire, plis réutilisés'
    report['train_sha256']=train_sha
    inputs=[ROOT/f'research/campagne_{campaign}/' / f'{prefix}_{f}.npz'
            for campaign,prefix in [('p22','fold'),('p25','fold'),('p25bis','final_fold')]
            for f in range(1,6)]
    report['input_sha256']={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in inputs if p.exists()}
    segments.to_csv(OUT/'segments.csv',index=False)
    np.savez_compressed(OUT/'oof_aligned.npz',idx=np.arange(n),fold=fold,**p)
    (OUT/'results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report['contrasts'],indent=2))
if __name__=='__main__': main()
