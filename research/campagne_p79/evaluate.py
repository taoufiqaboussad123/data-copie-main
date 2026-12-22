"""Score frozen predictions on fold 1 only. CPU limit precedes numerical imports."""
from .nested import ROOT,OUT,CPU,sha,data
from threadpoolctl import threadpool_limits
import numpy as np
import pandas as pd
import json,time
def boot(tags,delta):
    codes,_=pd.factorize(tags)
    counts=np.bincount(codes)
    sums=np.column_stack([np.bincount(codes,weights=delta[:,j]) for j in range(3)])
    rng=np.random.default_rng(790079)
    samples=[]
    for _ in range(50):
        idx=rng.integers(len(counts),size=(100,len(counts)))
        samples.append(sums[idx].sum(1)/counts[idx].sum(1)[:,None])
    return len(counts),np.quantile(np.vstack(samples),[.025,.975,.025/3,1-.025/3],axis=0)
def main():
    ts=time.monotonic()
    meta=json.loads((OUT/'fit.json').read_text(encoding='utf8'))
    assert sha(OUT/'predictions.npz')==meta['predictions_sha256']
    d,it,iv,_=data()
    v=d.iloc[iv].reset_index(drop=True)
    with np.load(OUT/'predictions.npz',allow_pickle=False) as npz:z=dict(npz)
    assert np.array_equal(iv,z['idx']) and not np.any(z['common']&~z['eligible'])
    y=v.discount.to_numpy()
    seller=v.seller_id.to_numpy()
    geo=(v.city.astype(str)+'|'+np.floor(v.lat/.04).astype(str)+'|'+np.floor(v.lon/.04).astype(str)).to_numpy()
    assert np.all(z['T0'][v.price_firm.eq(1)]==z['T2'][v.price_firm.eq(1)])
    assert abs(abs(y-z['T0']).mean()-3.209755)<1e-6
    mae=[];tests=[];cities=[];parts=[]
    for matched in (False,True):
        suffix='_matched' if matched else ''
        cohort='commun' if matched else 'principal'
        coverage=z['common'] if matched else z['eligible']
        assert coverage.sum()>0
        predictions=np.column_stack([z['T0'],z['T1'+suffix],z['T2'+suffix],z['T3']])
        loss=np.abs(y[:,None]-predictions)
        delta=loss[:,[0,1,3]]-loss[:,2:3]
        assert np.all(delta[~coverage]==0)
        checks={'global':np.ones(len(v),bool),'couvert':coverage,'non_couvert':~coverage,'negociable':v.price_firm.eq(0).to_numpy(),
                'professionnel':v.seller_type.eq('dealer').to_numpy(),'particulier':v.seller_type.eq('private').to_numpy(),
                'ancien':v.reg_year.le(2011).to_numpy(),'km_absent':v.km.isna().to_numpy(),
                'couvert_pro':coverage&v.seller_type.eq('dealer').to_numpy(),'couvert_particulier':coverage&v.seller_type.eq('private').to_numpy(),
                '5-9':coverage&(z['m']<10),'10-19':coverage&(z['m']>=10)&(z['m']<20),'20+':coverage&(z['m']>=20)}
        for label,ix in checks.items():
            if not ix.any():continue
            scores=loss[ix].mean(0)
            gains=delta[ix].mean(0)
            mae.append(dict(cohorte=cohort,segment=label,n=int(ix.sum()),couverts=int((coverage&ix).sum()),
                         **{f'T{k}':scores[k] for k in range(4)},gain0=gains[0],gain1=gains[1],gain3=gains[2]))
            if label not in ('global','couvert'):continue
            for typ,keys in [('vendeur',seller),('spatial',geo)]:
                nb,q=boot(keys[ix],delta[ix])
                for j,control in enumerate(['T0','T1','T3']):
                    vec=delta[ix,j]
                    tests.append(dict(cohorte=cohort,segment=label,controle=control,blocs=typ,n_blocs=nb,
                        gain=vec.mean(),bas95=q[0,j],haut95=q[1,j],bas_corr=q[2,j],haut_corr=q[3,j],
                        mieux=(vec>1e-12).sum(),pire=(vec< -1e-12).sum(),egal=(abs(vec)<=1e-12).sum()))
        for city in sorted(v.city.unique()):
            mask=v.city.eq(city).to_numpy()
            cities.append(dict(cohorte=cohort,ville=city,n=int(mask.sum()),eligible=int((mask&coverage).sum()),
                **{f'T{k}':loss[mask,k].mean() for k in range(4)},
                **{f'gain{k}':delta[mask,j].mean() for j,k in enumerate([0,1,3])},
                **{f'sans_ville_gain{k}':delta[~mask,j].mean() for j,k in enumerate([0,1,3])}))
        for k in range(4):
            parts.append(dict(cohorte=cohort,arm='T'+str(k),mean_shift=np.mean(predictions[coverage,k]-predictions[coverage,0]),
                mae_shift=np.mean(abs(predictions[coverage,k]-predictions[coverage,0])),median_error=np.median(y[coverage]-predictions[coverage,k])))
    for name,rows in [('scores',mae),('comparaisons',tests),('villes',cities),('deplacements',parts)]:
        pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),mode='x',index=False,float_format='%.10f')
    print(pd.DataFrame(mae).query("segment in ['global','couvert']").to_string(index=False))
    print(pd.DataFrame(tests).query("cohorte=='commun' and segment=='global'").to_string(index=False))
    print(pd.DataFrame(cities).groupby('cohorte')[['sans_ville_gain0','sans_ville_gain1','sans_ville_gain3']].agg(['min','max']))
    inputs=[OUT/x for x in ['PROTOCOLE.md','nested.py','fit.py','evaluate.py','predictions.npz','fit.json','inner_1.npz','inner_2.npz','inner_3.npz','scores.csv','comparaisons.csv','villes.csv','deplacements.csv']]
    inputs+=[ROOT/p for p in ['data/train.csv','research/campagne_p45/oof_aligned.npz','research/campagne_p22/fold_1.npz',
        'research/campagne_p53/run.py','research/campagne_p46/run.py','research/campagne_p44/run.py','research/submission8/prepare.py',
        'research/campagne_p22/run.py','research/campagne_p20/run_p20a.py','research/campagne_p20/run_p20d.py',
        'research/campagne_p9/run_lambda_screen.py','research/campagne_01/validation.py','research/campagne_01/decote.py']]
    with (OUT/'manifest.json').open('x',encoding='utf8') as file:
        json.dump(dict(external_fold=1,n_eval=len(iv),seed=220319,internal=790001,bootstrap=790079,CPU=CPU,eval_seconds=time.monotonic()-ts,
            sha256={p.relative_to(ROOT).as_posix():sha(p) for p in inputs}),file,indent=2)
if __name__=='__main__':
    with threadpool_limits(1):main()
