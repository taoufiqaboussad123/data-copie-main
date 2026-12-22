"""Analyze completed artifacts only, without fitting models or using test labels."""
from pathlib import Path
import importlib.metadata as md
import json, platform, sys, hashlib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]; WORK=Path(__file__).resolve().parent
OUT=ROOT/'deliverables/P107';OUT.mkdir(exist_ok=False)
d=pd.read_csv(ROOT/'data/train.csv',usecols=lambda c:c!='n_messages')
assert len(d)==5000 and d.id.is_unique
y=d.discount.to_numpy(float);seller=d.seller_id.astype(str).to_numpy()
registry=json.loads((ROOT/'deliverables/P106/group_folds.json').read_text())
folds=np.zeros(len(d),int);groups=[]
for j in registry:
    f=j['fold'];it=np.asarray(j['train_idx']);iv=np.asarray(j['valid_idx']);assert not np.intersect1d(it,iv).size
    assert len(it)+len(iv)==len(d) and not set(seller[it])&set(seller[iv]) and (folds[iv]==0).all();folds[iv]=f
    groups.append(dict(fold=f,n_train=len(it),n_valid=len(iv),shared_sellers=0))
assert (folds>0).all()
b=pd.read_csv(ROOT/'deliverables/P106/P106_grouped_oof.csv').set_index('idx').loc[np.arange(len(d))]
assert np.array_equal(b.id,d.id) and np.allclose(b.y,y) and np.array_equal(b.fold,folds)
files=sorted((ROOT/'p107_results_group').glob('fold_*.csv'))
p=pd.concat([pd.read_csv(f) for f in files],ignore_index=True).sort_values('idx')
iv=p.idx.to_numpy(int);assert p.idx.is_unique and np.array_equal(p.id,d.id.iloc[iv]) and np.allclose(p.y,y[iv]) and np.array_equal(p.fold,folds[iv]);assert np.isfinite(p.catboost_median).all()
for f in p.fold.unique():assert np.array_equal(np.flatnonzero(folds==f),p.loc[p.fold.eq(f),'idx'].to_numpy())
base=b.pool_control.to_numpy(); model=p.catboost_median.to_numpy();baseline=base[iv];delta=np.abs(y[iv]-baseline)-np.abs(y[iv]-model)

def bootstrap(g,s,seed=107000):
    _,i=np.unique(s,return_inverse=True);sums=np.bincount(i,weights=g);counts=np.bincount(i);rng=np.random.default_rng(seed);a=[]
    for _ in range(25):
        k=rng.integers(len(sums),size=(200,len(sums)));a.extend((sums[k].sum(1)/counts[k].sum(1)).tolist())
    return np.quantile(a,[.025,.975]).tolist()

res=[];fr=[];seg=[];sr=[]
controls=['pool_control','hurdle_control','censored_control','pool_AE_I','pool_AE_T']
for scope,ind in [('group_complete_p106',np.arange(len(d))),('group_p107_completed_matched',iv)]:
    for c in controls:
        pred=b[c].to_numpy()[ind];g=np.abs(y[ind]-base[ind])-np.abs(y[ind]-pred);ci=bootstrap(g,seller[ind]);
        res.append(dict(scope=scope,model='P106_'+c,n=len(ind),folds=len(np.unique(folds[ind])),mae=float(np.abs(y[ind]-pred).mean()),reference='P106_pool_control',gain=float(g.mean()),ci95_low=ci[0],ci95_high=ci[1],status='archived_control'))
ci=bootstrap(delta,seller[iv])
res.append(dict(scope='group_p107_completed_matched',model='catboost_median',n=len(iv),folds=p.fold.nunique(),mae=float(np.abs(y[iv]-model).mean()),reference='P106_pool_control',gain=float(delta.mean()),ci95_low=ci[0],ci95_high=ci[1],status='partial_rejected_direct_median'))
for name,status in [('catboost_hurdle','not_run_execution_block'),('catboost_p106_cdf_pool','not_run_execution_block'),('tabpfn_median','not_run_rules_and_dependency'),('historical_CDF_reconstruction','failed_T3_parity')]:
    res.append(dict(scope='not_scored',model=name,n=0,folds=0,status=status))
for f in range(1,6):
    ind=np.flatnonzero(folds==f);rb=np.mean(abs(y[ind]-base[ind]))
    for c in controls:
        mae=np.mean(abs(y[ind]-b[c].to_numpy()[ind]));fr.append(dict(protocol='seller_group_106',seed=106,fold=f,model='P106_'+c,n=len(ind),mae=mae,reference_mae=rb,gain=rb-mae,status='archived_control'))
    m=p.fold.eq(f).to_numpy()
    fr.append(dict(protocol='seller_group_106',seed=106,fold=f,model='catboost_median',n=int(m.sum()),mae=float(np.abs(p.y[m]-p.catboost_median[m]).mean()) if m.any() else np.nan,reference_mae=rb,gain=float(delta[m].mean()) if m.any() else np.nan,status='measured_partial' if m.any() else ('blocked_execution' if f in (1,3) else 'not_planned_pilot')))

price=d.price_mad.to_numpy(float);price=np.where(price<1000,price*1000,price);q25,q75=np.nanquantile(price,[.25,.75]);old=(2019-d.reg_year.to_numpy(float))>=12
km=d.km.isna().to_numpy();flex=d.price_firm.eq(0).to_numpy();dealer=d.seller_type.eq('dealer').to_numpy();private=d.seller_type.eq('private').to_numpy()
segments={'all':np.ones(len(d),bool),'firm':~flex,'negotiable':flex,'dealer':dealer,'private':private,'km_missing':km,'km_known':~km,'old_age_ge12':old,'old_km_known':old&~km,'old_negotiable_no_km':old&flex&km,'private_negotiable_no_km':private&flex&km,'dealer_negotiable_no_km':dealer&flex&km,'private_negotiable_km_known':private&flex&~km,'dealer_negotiable_km_known':dealer&flex&~km,'price_q1':price<=q25,'price_q4':price>=q75}
for c,pred in [('catboost_median',model)]+[('P106_'+c,b[c].to_numpy()[iv]) for c in controls]:
    e=np.abs(y[iv]-pred);eb=np.abs(y[iv]-baseline);r=y[iv]-pred
    for name,mask in segments.items():
        m=mask[iv]
        if m.any():seg.append(dict(protocol='seller_group_106_matched',model=c,segment=name,n=int(m.sum()),mae=e[m].mean(),reference_mae=eb[m].mean(),gain=(eb[m]-e[m]).mean(),median_residual=np.median(r[m]),error_share=e[m].sum()/e.sum()))
for s,indices in pd.Series(np.arange(len(iv))).groupby(seller[iv]):
    k=indices.to_numpy();sr.append(dict(protocol='seller_group_106_matched',seller_id=s,n=len(k),model='catboost_median',mae=float(np.abs(y[iv][k]-model[k]).mean()),reference_mae=float(np.abs(y[iv][k]-baseline[k]).mean()),gain=float(delta[k].mean()),median_residual=float(np.median(y[iv][k]-model[k]))))

# P104 historical reference separately, paired same rows across repeated seeds.
hpred={};hfold={};hshare=[]
for seed in (84471613,84471614):
    h=pd.read_csv(ROOT/f'deliverables/P104/oof_P104_{seed}.csv').set_index('idx').loc[np.arange(len(d))]
    assert np.array_equal(h.id,d.id) and np.allclose(h.y,y);hpred[seed]=h.P103T_P104.to_numpy(float);hfold[seed]=h.fold.to_numpy(int)
    for f in range(1,6):
        with np.load(ROOT/f'research/campagne_p83_quater_reprise/fold_{seed}_{f}.npz',allow_pickle=False) as z:
            ix=z['idx'];it=z['train_idx'];assert np.array_equal(ix,np.flatnonzero(hfold[seed]==f)) and np.array_equal(d.id.iloc[ix],z['id'])
        hshare.append(dict(seed=seed,fold=f,shared_sellers=len(set(seller[it])&set(seller[ix]))))
        fr.append(dict(protocol='historical_P83',seed=seed,fold=f,model='P104T',n=len(ix),mae=float(np.abs(y[ix]-hpred[seed][ix]).mean()),status='archived_reference_not_group_comparable'))
err=np.mean([np.abs(y-z) for z in hpred.values()],axis=0);r=np.mean([y-z for z in hpred.values()],axis=0)
res.append(dict(scope='historical_P83_two_seeds_same_rows',model='P104T',n=5000,folds=10,mae=float(err.mean()),status='archived_reference_not_group_comparable'))
for name,m in segments.items():
    if m.any():seg.append(dict(protocol='historical_P83_two_seeds_same_rows',model='P104T',segment=name,n=int(m.sum()),mae=err[m].mean(),median_residual=np.median(r[m]),error_share=err[m].sum()/err.sum()))
for s,indices in pd.Series(np.arange(len(d))).groupby(seller):
    k=indices.to_numpy();sr.append(dict(protocol='historical_P83_two_seeds_same_rows',seller_id=s,n=len(k),model='P104T',mae=float(err[k].mean()),median_residual=float(np.median(r[k]))))

pd.DataFrame(res).to_csv(OUT/'P107_RESULTS.csv',index=False)
pd.DataFrame(fr).to_csv(OUT/'P107_FOLD_RESULTS.csv',index=False)
pd.DataFrame(seg).to_csv(OUT/'P107_SEGMENTS.csv',index=False)
pd.DataFrame(sr).to_csv(OUT/'P107_SELLER_RESULTS.csv',index=False)
p.assign(P106_pool_control=baseline,P106_hurdle_control=b.hurdle_control.to_numpy()[iv],P106_censored_control=b.censored_control.to_numpy()[iv],seller_id=seller[iv]).to_csv(OUT/'P107_partial_group_OOF.csv',index=False)

diag=dict(completed_p107_folds=sorted(map(int,p.fold.unique())),n_completed=len(iv),grouped_folds=groups,historical_shared_sellers=hshare,
          p104_seed_mae={str(s):float(np.abs(y-z).mean()) for s,z in hpred.items()},p104_pooled_mae=float(err.mean()),
          catboost_vs_pool=dict(mae=float(np.abs(y[iv]-model).mean()),reference_mae=float(np.abs(y[iv]-baseline).mean()),gain=float(delta.mean()),ci95=ci,
             residual_corr=float(np.corrcoef(y[iv]-model,y[iv]-baseline)[0,1]),signed_median_residual=float(np.median(y[iv]-model)),
             base_median_residual=float(np.median(y[iv]-baseline)),fraction_lower_abs_error=float((delta>0).mean()),fraction_higher_abs_error=float((delta<0).mean()),
             observationwise_oracle_mae=float(np.minimum(np.abs(y[iv]-model),np.abs(y[iv]-baseline)).mean())),
          price_quartile_cut_mad=[float(q25),float(q75)])
(OUT/'P107_DIAGNOSTICS.json').write_text(json.dumps(diag,indent=2),encoding='utf8')
parity=json.loads((ROOT/'p106_cdf/parity_84471613_1.json').read_text());cfg=json.loads((ROOT/'p107_results_group/config.json').read_text());audit=json.loads((WORK/'audit.json').read_text())
env=dict(analysis_runtime=dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,pandas=pd.__version__),
    historical_P28_manifest=json.loads((ROOT/'research/campagne_p28/manifest.json').read_text(encoding='utf8'))['packages'],
    historical_P28_python=json.loads((ROOT/'research/campagne_p28/manifest.json').read_text(encoding='utf8'))['python'],
    P104_archive=json.loads((ROOT/'deliverables/P104/environment.json').read_text()),P106_archive=json.loads((ROOT/'deliverables/P106/environment.json').read_text()),
    capture_runtime=parity,benchmark_config=cfg,benchmark_execution_status='interrupted_after_fold_1_automatic_review_flagged_Visual_Studio_telemetry',
    manifest_audit=dict(rows=audit['manifest_rows'],ok=audit['manifest_ok'],issues=len(audit['manifest_issues'])),
    pretrained_policy='not authorized by historical HANDOVER; no TabPFN in benchmark environment; no install or weight download')
(OUT/'P107_ENVIRONMENT.json').write_text(json.dumps(env,indent=2),encoding='utf8')
print(json.dumps(diag['catboost_vs_pool'],indent=2));print('P104 pooled',diag['p104_pooled_mae'],'completed',diag['completed_p107_folds'])
