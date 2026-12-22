"""Comparaison locale des CSV et artefacts, sans entraînement."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import hashlib,json,time
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
LEVELS=np.array([.05,.10,.20,.35,.50,.65,.80,.90,.95])
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def stats(a,b):
    d=b-a; v=abs(d)
    corr=float(np.corrcoef(a,b)[0,1]) if np.std(a)>0 and np.std(b)>0 else None
    return dict(n=len(a),exact_equal=int((d==0).sum()),exact_pct=float((d==0).mean()*100),
        equal_1e_12=int((v<=1e-12).sum()),mean_abs=float(v.mean()),median_abs=float(np.median(v)),
        max_abs=float(v.max()),mean_signed=float(d.mean()),correlation=corr,
        abs_quantiles=np.quantile(v,[0,.25,.5,.75,.9,.99,1]).tolist(),
        equal_rounded={str(k):int((np.round(a,k)==np.round(b,k)).sum()) for k in (1,2,5,6)})
def masks(d):
    firm=d.price_firm.eq(1).to_numpy(); missing=d.km.isna().to_numpy()
    old=d.reg_year.le(2011).to_numpy()
    return dict(tous=np.ones(len(d),bool),fermes=firm,negociables=~firm,
        dealer=d.seller_type.eq('dealer').to_numpy(),private=d.seller_type.eq('private').to_numpy(),
        km_absent=missing,km_present=~missing,anciens=old,recents=~old,
        anciens_negociables_sans_km=old&~firm&missing)
def read_sub(path,ids):
    # Lecture décimale aller-retour pour comparer les valeurs réellement exportées.
    a=pd.read_csv(ROOT/path,float_precision='round_trip')
    assert list(a.columns)==['id','discount'] and a.id.is_unique
    assert np.array_equal(a.id.to_numpy(),ids)
    assert np.isfinite(a.discount).all()
    return a.discount.to_numpy(float)
def qpred(z,u):
    p0=z['cdf_p0']; L=p0+(1-p0)*z['cdf_pm']; out=np.zeros(len(u))
    for i in range(len(u)):
        if u[i]<=p0[i]: continue
        if u[i]<=L[i]: out[i]=.3
        else:
            t=(u[i]-L[i])/(1-L[i]) if L[i]<1 else 0.
            out[i]=np.interp(t,np.r_[0.,LEVELS,1.],np.r_[z['cdf_lo'][i],z['cdf_q'][i],z['cdf_hi'][i]])
    return out
def main():
    start=time.perf_counter()
    cols=['id','price_firm','km','reg_year','seller_type','city']
    d=pd.read_csv(ROOT/'data/test.csv',usecols=cols); ids=d.id.to_numpy()
    p11='submissions/submission11_adaptive_geo.csv'; p12='submissions/submission12_pit_geo_blend.csv'
    a=read_sub(p11,ids); c=read_sub(p12,ids)
    s11m=json.loads((ROOT/'research/campagne_p46/submission11_manifest.json').read_text(encoding='utf8'))
    s12m=json.loads((ROOT/'research/submission12/manifest.json').read_text(encoding='utf8'))
    assert sha(ROOT/p11)==s11m['sha256'][p11] and sha(ROOT/p12)==s12m['sha256'][p12]
    artifact_checks={}
    for rel in ('research/submission12/run1.npz','research/submission12/run2.npz',
                'research/submission12/prepare.py','data/test.csv'):
        artifact_checks[rel]=sha(ROOT/rel)==s12m['sha256'][rel]
    assert all(artifact_checks.values())
    with np.load(ROOT/'research/submission12/run1.npz',allow_pickle=False) as z, \
         np.load(ROOT/'research/submission12/run2.npz',allow_pickle=False) as z2:
        assert np.array_equal(z['id'],ids) and np.array_equal(z2['id'],ids)
        t3=z['S11'].copy(); flex=d.price_firm.eq(0).to_numpy()
        t3[flex]=qpred(z,z['local_level'])[flex]
        checks=dict(artifact_sha256=artifact_checks,s11_vs_archive_max=float(abs(a-z['S11']).max()),
            t3_reconstructed_max=float(abs(t3-z['T3']).max()),
            t4_from_archive_max=float(abs(c-(.5*z['S11']+.5*z['T3'])).max()),
            t4_from_csv_s11_max=float(abs(c-(.5*a+.5*t3)).max()),
            csv_vs_run1_max=float(abs(c-z['T4']).max()),
            run1_run2_t4_max=float(abs(z['T4']-z2['T4']).max()),
            csv_matches_run1_exact=bool(np.array_equal(c,z['T4'])),
            run1_run2_t4_exact=bool(np.array_equal(z['T4'],z2['T4'])),
            quantiles_monotone=bool(np.all(np.diff(z['cdf_q'],axis=1)>=0)),
            same_order=True,unique_ids=bool(d.id.is_unique))
    assert max(checks[k] for k in ('s11_vs_archive_max','t3_reconstructed_max','t4_from_archive_max',
            't4_from_csv_s11_max','csv_vs_run1_max','run1_run2_t4_max'))<1e-10
    rows=[]
    for group,m in masks(d).items():
        if m.any(): rows.append(dict(source='test',segment=group,**stats(a[m],c[m])))
    for city,ix in d.groupby('city').groups.items():
        ix=np.asarray(ix); rows.append(dict(source='test',segment='city='+str(city),**stats(a[ix],c[ix])))
    train=pd.read_csv(ROOT/'data/train.csv',usecols=cols+['discount'])
    validation={}
    for seed in (84471613,84471614):
        v=np.full(len(train),np.nan); w=v.copy()
        for f in range(1,6):
            with np.load(ROOT/f'research/campagne_p83_quater_reprise/fold_{seed}_{f}.npz',allow_pickle=False) as z:
                ix=z['idx']; assert np.array_equal(z['id'],train.id.iloc[ix].to_numpy(dtype=str))
                assert np.isnan(v[ix]).all()
                v[ix]=z['S11']; w[ix]=z['T4']
        assert np.isfinite([v,w]).all()
        y=train.discount.to_numpy(float)
        validation[str(seed)]=dict(s11_mae=float(abs(y-v).mean()),t4_mae=float(abs(y-w).mean()),
            differences=stats(v,w),segments={})
        for group,m in masks(train).items():
            if m.any():
                item=stats(v[m],w[m]); item['gain_mae']=float((abs(y[m]-v[m])-abs(y[m]-w[m])).mean())
                validation[str(seed)]['segments'][group]=item
    p5='submissions/submission5_decote_net_20261213.csv'
    p6='submissions/submission_p10_rank2_decote_net_20261214.csv'
    v5=read_sub(p5,ids); v6=read_sub(p6,ids)
    old=json.loads((ROOT/'research/campagne_p10/submission5_vs_submission6_comparison.json').read_text(encoding='utf8'))
    hist=dict(p5_sha256=sha(ROOT/p5),p6_sha256=sha(ROOT/p6),differences=stats(v5,v6),
        archived_reported_scores=old['global']['scores_reported_by_user'],
        note='La liste Kaggle consultée lors de l’envoi S12 affichait 3,07458 pour la référence 59881848 et 3,07324 pour S5. L’archive historique rapportait 3,07324 pour les deux.')
    result=dict(public_scores=dict(S11=2.90427,S12=2.90427,
          source='Score S12 communiqué et statut COMPLETE observé lors de l’envoi',
          s11_ref=59984238,s12_ref=60078612),
        sha256={p11:sha(ROOT/p11),p12:sha(ROOT/p12)},checks=checks,
        test=rows[0],validation=validation,history=hist,seconds=time.perf_counter()-start)
    (OUT/'results.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf8')
    flat=[]
    for row in rows:
        row=row.copy()
        for k in ('abs_quantiles','equal_rounded'): row.pop(k)
        flat.append(row)
    pd.DataFrame(flat).to_csv(OUT/'segments_test.csv',index=False)
    print(json.dumps(dict(test=result['test'],checks=checks,seconds=result['seconds']),indent=2))
if __name__=='__main__': main()
