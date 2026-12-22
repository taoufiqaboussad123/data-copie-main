"""Analyse des OOF sauvegardées, sans réentraînement."""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
def save(name,obj):
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    d=pd.read_csv(ROOT/'data/train.csv',usecols=lambda c:c!='n_messages')
    y=d.discount.to_numpy(float); n=len(y)
    pred={k:np.full(n,np.nan) for k in ('s9','base','noM','full','blend_base','blend_noM','blend_full')}
    fold=np.zeros(n,int); eco={k:np.full(n,np.nan) for k in ('A','B','D')}
    infos=[]
    for j in range(1,6):
        with np.load(OUT/f'fold_{j}.npz',allow_pickle=False) as z:
            ix=z['idx']; assert len(ix)==1000 and not fold[ix].any()
            fold[ix]=j
            for k in pred: pred[k][ix]=z[k]
            for k in eco: eco[k][ix]=z[k]
        infos.append(json.loads((OUT/f'curves_{j}.json').read_text(encoding='utf-8')))
    assert (fold>0).all() and all(np.isfinite(p).all() for p in pred.values())
    # PLAN P35 impose la conservation de S9 sur les fermes. Les sorties brutes
    # de run.py imposaient zéro aux candidats. Corriger uniquement cette règle,
    # avant toute mesure, sans modifier les archives ni réentraîner.
    firm=d.price_firm.eq(1).to_numpy()
    for k in ('base','noM','full','blend_base','blend_noM','blend_full'):
        pred[k][firm]=pred['s9'][firm]
    for k in ('base','noM','full'):
        assert np.allclose(pred['blend_'+k],.5*(pred['s9']+pred[k]),atol=1e-12,rtol=0)
    assert all(np.array_equal(p[firm],pred['s9'][firm]) for p in pred.values())
    np.savez_compressed(OUT/'oof_aligned.npz',id=d.id.to_numpy(dtype=str),idx=np.arange(n),fold=fold,
                        y=y,**pred,**eco)
    neg=d.price_firm.eq(0).to_numpy(); old=d.reg_year.le(2011).to_numpy()
    miss=d.km.isna().to_numpy(); pro=d.seller_type.eq('dealer').to_numpy()
    masks=dict(all=np.ones(n,bool),priority=neg&old&miss,neg=neg,firm=~neg,
        neg_km_missing=neg&miss,neg_km_known=neg&~miss,neg_old=neg&old,neg_recent=neg&~old,
        neg_recent_missing=neg&~old&miss,neg_dealer=neg&pro,neg_private=neg&~pro)
    scores={}; rows=[]
    for k,p in pred.items():
        e=y-p; gain=abs(y-pred['s9'])-abs(e)
        scores[k]=dict(mae=float(abs(e).mean()),gain=float(gain.mean()),
            fold_mae=[float(abs(e[fold==j]).mean()) for j in range(1,6)],
            fold_gain=[float(gain[fold==j].mean()) for j in range(1,6)],
            leave_one_fold_gain=[float(gain[fold!=j].mean()) for j in range(1,6)],
            residual_corr_neg=float(np.corrcoef(e[neg],(y-pred['s9'])[neg])[0,1]))
        for label,m in masks.items():
            r=e[m]
            rows.append(dict(model=k,segment=label,n=int(m.sum()),mae=float(abs(r).mean()),
                gain=float(gain[m].mean()),mean_residual=float(r.mean()),median_residual=float(np.median(r)),
                under=float((r>0).mean()),over=float((r<0).mean())))
    pd.DataFrame(rows).to_csv(OUT/'segments.csv',index=False)
    bias=[]
    # Bandes ancrées sur S9, communes à tous les modèles.
    for l,h in zip([0,.3,3,6,10,15,20],[.3,3,6,10,15,20,101]):
        m=neg&(pred['s9']>=l)&(pred['s9']<h)
        if not m.any(): continue
        for k,p in pred.items():
            r=(y-p)[m]
            bias.append(dict(band=f'[{l},{h}[',model=k,n=int(m.sum()),mae=float(abs(r).mean()),
                mean_residual=float(r.mean()),median_residual=float(np.median(r)),
                under=float((r>0).mean()),over=float((r<0).mean())))
    pd.DataFrame(bias).to_csv(OUT/'conditional_bias.csv',index=False)
    thresholds={}
    for k,p in pred.items():
        thresholds[k]={f'{l}-{h}':float(abs(np.clip(y,l,h)-np.clip(p,l,h)).mean())
            for l,h in [(0,.3),(.3,3),(3,6),(6,10),(10,15),(15,20),(20,100)]}
        assert abs(sum(thresholds[k].values())-scores[k]['mae'])<1e-9
    # Trois contrastes prédéfinis, deux regroupements. Bootstrap de grappes apparié.
    contrasts={'full_vs_s9':('blend_full','s9',masks['all']),
        'full_vs_noM':('blend_full','blend_noM',masks['all']),
        'full_vs_noM_missing':('blend_full','blend_noM',neg&miss)}
    boot={}
    for group,labels in dict(seller=d.seller_id.astype(str),
            make_model=d.make.astype(str)+'|'+d.model.astype(str)).items():
        _,codes=np.unique(labels,return_inverse=True); ng=int(codes.max()+1)
        sums=[]; counts=[]; means=[]
        for name,(a,b,m) in contrasts.items():
            g=(abs(y-pred[b])-abs(y-pred[a]))*m
            sums.append(np.bincount(codes,weights=g,minlength=ng))
            counts.append(np.bincount(codes,weights=m.astype(float),minlength=ng))
            means.append(float(g.sum()/m.sum()))
        sums=np.array(sums); counts=np.array(counts)
        samples=np.empty((10000,len(contrasts))); rng=np.random.default_rng(350035)
        for i in range(len(samples)):
            w=np.bincount(rng.integers(0,ng,ng),minlength=ng)
            den=counts@w
            if np.any(den==0): raise ValueError('Bootstrap sans observations')
            samples[i]=(sums@w)/den
        boot[group]={name:dict(gain=means[j],lower=float(np.quantile(samples[:,j],.05/6)),
            upper_descriptive=float(np.quantile(samples[:,j],1-.05/6)),clusters=ng)
            for j,name in enumerate(contrasts)}
    s=scores['blend_full']
    selected=bool(s['gain']>=.03 and sum(x>0 for x in s['fold_gain'])>=4 and
        all(x>0 for x in s['leave_one_fold_gain']) and
        all(boot[g]['full_vs_s9']['lower']>0 for g in boot))
    mechanism=all(boot[g][c]['lower']>0 for g in boot for c in ('full_vs_noM','full_vs_noM_missing'))
    # Effets partiels centrés à zéro, autres variables fixes. Pas d'interprétation causale.
    curves=[]
    grid=np.linspace(-.4,.4,81)
    for j,info in enumerate(infos,1):
        for mode in ('base','noM','full'):
            z=info[mode]; bx=z['coef_x']; bw=z['coef_w']
            def coef(name,which):
                if which=='x':
                    sd=z['xstd'].get(name,0); return bx.get(name,0)/sd if sd else 0
                sd=z['wstd'].get(name,0); return bw.get(name,0)/sd if sd else 0
            for feature in ('A','D'):
                for missing in (0,1):
                    for proflag in (0,1):
                        for service,non,absent in [('oui',0,0),('non',1,0),('absent',0,1)]:
                            for value in grid:
                                def effect(v):
                                    terms={feature:v}
                                    for t,k in enumerate(z['knots'][feature]):
                                        terms[feature+'_hinge'+str(t)]=max(v-k,0)
                                    e=sum(coef(k,'x')*v for k,v in terms.items())
                                    for k,v in terms.items():
                                        for suffix,m in [('M',missing),('pro',proflag),('non',non),('absent',absent)]:
                                            e+=coef(k+'*'+suffix,'w')*v*m
                                    return e
                                curves.append((j,mode,feature,missing,proflag,service,float(value),float(effect(value)-effect(0))))
    pd.DataFrame(curves,columns=['fold','model','feature','km_missing','dealer','service','log_gap','effect_vs_zero']).to_csv(OUT/'curves.csv',index=False)
    stability={}
    for mode in ('base','noM','full'):
        sub=[v[mode] for v in infos]
        stability[mode]=dict(max_gap=max(v['gap'] for v in sub),
            iterations=[v['iterations'] for v in sub],n_x=[v['n_x'] for v in sub],n_w=[v['n_w'] for v in sub])
    result=dict(seed=220319,rows=n,scores=scores,bootstrap=boot,
        bootstrap_method='10 000 grappes appariées, ratio par annonce, borne basse percentile Bonferroni unilatérale 0.05/6',
        selection=selected,m_missing_mechanism_supported=bool(mechanism),
        priority_n=int((neg&old&miss).sum()),threshold_losses=thresholds,solver=stability,
        oof_sha256=sha(OUT/'oof_aligned.npz'),train_sha256=sha(ROOT/'data/train.csv'),
        source_sha256={f'fold_{j}.npz':sha(OUT/f'fold_{j}.npz') for j in range(1,6)})
    save('results.json',result)

if __name__=='__main__': main()
