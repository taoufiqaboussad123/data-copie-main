"""Préparation locale S12, sans envoi ni opération Git."""
import os,sys,time,json,hashlib,subprocess
from pathlib import Path
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
SUB=ROOT/'submissions/submission12_pit_geo_blend.csv'
S11=ROOT/'submissions/submission11_adaptive_geo.csv'

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save_json(name,data):
    (OUT/name).write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf8')

def supervise():
    if SUB.exists() or any((OUT/n).exists() for n in ('run1.npz','run2.npz','manifest.json')):
        raise FileExistsError('Archives S12 déjà présentes')
    start=time.perf_counter()
    for args in (['--fit','1'],['--fit','2'],['--finalize']):
        remaining=2400-(time.perf_counter()-start)
        if remaining<=0: raise TimeoutError('Budget de préparation épuisé')
        p=subprocess.run([sys.executable,'-B','-X','utf8',str(Path(__file__).resolve()),*args],
                         timeout=remaining)
        if p.returncode: return p.returncode
    return 0

if __name__=='__main__' and '--supervise' in sys.argv:
    sys.exit(supervise())

sys.path.insert(0,str(ROOT))
# L'import historique limite l'affinité CPU avant les bibliothèques numériques.
from research.campagne_p83_quater import run as q
from research.campagne_p83_bis import pilote as b
from research.campagne_p83_ter.run import local_geometry
from research.submission8.prepare import predict as s8_predict
from kit.check_submission import check as official_check
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
import sklearn,scipy,lightgbm

def inputs():
    confirmation=json.loads((ROOT/'research/campagne_p83_quater_reprise/results.json').read_text(encoding='utf8'))
    assert confirmation['criteria_passed'] is True
    manifest=json.loads((ROOT/'research/campagne_p46/submission11_manifest.json').read_text(encoding='utf8'))
    for rel,h in manifest['sha256'].items():
        if sha(ROOT/rel)!=h: raise RuntimeError('Empreinte historique différente '+rel)
    s9manifest=json.loads((ROOT/'research/submission9/manifest.json').read_text(encoding='utf8'))
    for rel in ('data/train.csv','data/test.csv','data/sample_submission.csv'):
        assert sha(ROOT/rel)==s9manifest['sha256'][rel]

def fit(run):
    start=time.perf_counter(); inputs()
    dest=OUT/f'run{run}.npz'
    if dest.exists(): raise FileExistsError(dest)
    read=lambda p:pd.read_csv(p,usecols=lambda c:c!='n_messages').reset_index(drop=True)
    tr=read(ROOT/'data/train.csv'); te=read(ROOT/'data/test.csv')
    assert len(tr)==5000 and len(te)==3000 and tr.id.is_unique and te.id.is_unique
    assert 'n_messages' not in tr and 'n_messages' not in te
    assert not set(tr.id)&set(te.id)
    te['discount']=np.nan
    b.p28.DEADLINE=start+2300
    branches=[s8_predict(tr,te,1,m) for m in ('A','historical','diversified')]
    s8=(branches[0]+(branches[1]+branches[2])/2)/2
    historical8=pd.read_csv(ROOT/'submissions/submission8_blend_AD.csv',float_precision='round_trip')
    assert np.array_equal(historical8.id,te.id)
    s8_diff=float(np.max(abs(s8-historical8.discount.to_numpy(float))))
    if s8_diff>1e-8: raise RuntimeError(f'Parité S8 insuffisante {s8_diff}')
    ext=b.p28.raw(tr,te,1)
    s11=q.adaptive(tr,te,.75*s8+.25*ext['amount'])
    old=pd.read_csv(S11,float_precision='round_trip')
    assert np.array_equal(old.id,te.id)
    s11_diff=float(np.max(abs(s11-old.discount.to_numpy(float))))
    if s11_diff>1e-8: raise RuntimeError(f'Parité S11 insuffisante {s11_diff}')
    print('Parité S8/S11',s8_diff,s11_diff,'temps',round(time.perf_counter()-start,1),flush=True)
    pit=np.full(len(tr),np.nan); rng=np.random.default_rng(830830)
    for j,(ia,ib) in enumerate(KFold(3,shuffle=True,random_state=830219).split(tr)):
        assert not np.intersect1d(ia,ib).size
        pred=b.p28.raw(tr.iloc[ia].copy(),tr.iloc[ib].copy(),3000+j)
        left,right=b.cdf_interval(pred,tr.discount.to_numpy(float)[ib])
        pit[ib]=left+rng.random(len(ib))*(right-left)
        print('Sous-pli PIT',j+1,round(time.perf_counter()-start,1),flush=True)
    assert np.isfinite(pit).all() and ((pit>=0)&(pit<=1)).all()
    flex=tr.price_firm.eq(0).to_numpy(); tf=te.price_firm.eq(0).to_numpy()
    gu=pit[flex]; ts=tr.seller_id.to_numpy(); qs=te.seller_id.to_numpy()
    candidates,_=local_geometry(tr,te)
    level=np.full(len(te),float(np.median(gu))); counts=np.zeros(len(te),int)
    for i in np.flatnonzero(tf):
        near=candidates[i]; near=near[ts[near]!=qs[i]][:20]; counts[i]=len(near)
        if len(near): level[i]=b.median_weighted(gu,pit[near])
    t3=s11.copy(); t3[tf]=b.quantile(ext,level)[tf]
    t4=.5*s11+.5*t3
    assert np.isfinite([s11,t3,t4]).all() and ((t4>=0)&(t4<=100)).all()
    assert np.array_equal(t3[~tf],s11[~tf])
    np.savez_compressed(dest,id=te.id.to_numpy(dtype=str),S8=s8,P22=ext['amount'],S11=s11,
        T3=t3,T4=t4,pit_train=pit,local_level=level,neighbors=counts,
        **{'cdf_'+k:v for k,v in ext.items()})
    save_json(f'run{run}.json',dict(seconds=time.perf_counter()-start,cpu_affinity_limit=b.CPU,
        s8_parity_max=s8_diff,s11_parity_max=s11_diff,train_rows=len(tr),test_rows=len(te),
        internal_folds=3,pit_seed=830830,split_seed=830219))

def finalize():
    inputs()
    te=pd.read_csv(ROOT/'data/test.csv',usecols=lambda c:c!='n_messages')
    sample=pd.read_csv(ROOT/'data/sample_submission.csv')
    assert np.array_equal(te.id,sample.id)
    with np.load(OUT/'run1.npz',allow_pickle=False) as a,np.load(OUT/'run2.npz',allow_pickle=False) as c:
        assert np.array_equal(a['id'],te.id.to_numpy(dtype=str)) and np.array_equal(a['id'],c['id'])
        diffs={k:float(np.max(abs(a[k]-c[k]))) for k in a.files if k!='id'}
        exact={k:bool(np.array_equal(a[k],c[k])) for k in a.files}
        if max(diffs.values())>1e-8: raise RuntimeError('Reproductibilité insuffisante')
        s11=a['S11'].copy(); t4=a['T4'].copy(); t3=a['T3'].copy()
        counts=a['neighbors'].copy()
    old=pd.read_csv(S11,float_precision='round_trip')
    assert np.array_equal(old.id,te.id)
    s11_parity=float(np.max(abs(s11-old.discount.to_numpy(float))))
    assert s11_parity<=1e-8 and np.max(abs(t4-.5*s11-.5*t3))<1e-10
    assert len(t4)==3000 and np.isfinite(t4).all() and ((t4>=0)&(t4<=100)).all()
    with SUB.open('x',encoding='utf8',newline='') as f:
        pd.DataFrame(dict(id=te.id,discount=t4)).to_csv(f,index=False,float_format='%.17g')
    checked=official_check(SUB)
    back=pd.read_csv(SUB,float_precision='round_trip')
    assert list(back.columns)==['id','discount'] and len(back)==3000 and back.id.is_unique
    assert np.array_equal(back.id,te.id) and np.array_equal(back.discount,t4)
    delta=t4-old.discount.to_numpy(float)
    def stats(v):
        return dict(mean=float(np.mean(v)),min=float(np.min(v)),max=float(np.max(v)),
                    quantiles=np.quantile(v,[.01,.1,.25,.5,.75,.9,.99]).tolist())
    oldsegment=te.price_firm.eq(0)&te.reg_year.le(2011)&te.km.isna()
    report=dict(status='pass',rows=len(t4),columns=list(back.columns),ids_order_exact=True,
        missing=int(back.isna().sum().sum()),infinite=int((~np.isfinite(t4)).sum()),
        official_check='pass',repro_max_abs=diffs,repro_exact=exact,s11_parity_max=s11_parity,
        prediction=stats(t4),s11_prediction=stats(old.discount.to_numpy(float)),
        delta_vs_s11=stats(delta),absolute_delta=stats(abs(delta)),
        old_segment_test_n=int(oldsegment.sum()),old_segment_abs_delta=stats(abs(delta[oldsegment])) if oldsegment.any() else None,
        neighbor_coverage=int((counts>0).sum()),cpu_affinity_limit=b.CPU,
        validation='P83-quater confirmé, voir research/campagne_p83_quater_reprise/BILAN.md',
        external_data=False,n_messages_used=False,kaggle_submitted=False)
    save_json('verification.json',report)
    paths=[SUB,S11,ROOT/'data/train.csv',ROOT/'data/test.csv',ROOT/'data/sample_submission.csv',
           ROOT/'kit/check_submission.py',ROOT/'research/campagne_p83_quater_reprise/results.json',
           ROOT/'research/campagne_p83_quater_reprise/verifications.json',Path(__file__),
           OUT/'run1.npz',OUT/'run2.npz',OUT/'run1.json',OUT/'run2.json',OUT/'verification.json']
    for folder in ('kit','research/campagne_01','research/campagne_p9','research/campagne_p20',
                   'research/campagne_p22','research/campagne_p28','research/submission8',
                   'research/campagne_p83_bis','research/campagne_p83_ter','research/campagne_p83_quater'):
        paths.extend((ROOT/folder).glob('*.py'))
    save_json('manifest.json',dict(recipe='T4 = 0.5*S11 + 0.5*T3',
        full_fit_fold=1,s8_modes=['A','historical','diversified'],
        s11='adaptive(0.75*S8 + 0.25*P22_shared)',
        pit=dict(inner_folds=3,split_seed=830219,model_seeds=[3000,3001,3002],random_seed=830830,
                 levels=b.p22.LEVELS.tolist(),p22_params=b.p22.PARAMS),
        geo=dict(radius_degrees=.04,max_neighbors=20,local_weight=1,global_weight=5,
                 same_city=True,exclude_same_seller=True,firm_unchanged=True),
        python=sys.version,versions=dict(numpy=np.__version__,pandas=pd.__version__,
            sklearn=sklearn.__version__,scipy=scipy.__version__,lightgbm=lightgbm.__version__),
        cpu_affinity_limit=b.CPU,sha256={p.relative_to(ROOT).as_posix():sha(p) for p in paths}))
    print('S12 préparé',SUB,flush=True)

if __name__=='__main__':
    if '--fit' in sys.argv: fit(int(sys.argv[-1]))
    elif '--finalize' in sys.argv: finalize()
    else: raise SystemExit('Utiliser --supervise')
