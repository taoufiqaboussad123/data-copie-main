"""Frozen OOF comparisons only. No estimators are fitted."""
from pathlib import Path
import hashlib
import json
import time

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    with np.load(ROOT / path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def main():
    start = time.perf_counter()
    train = ROOT / 'data/train.csv'
    d = pd.read_csv(train)
    y = d.discount.to_numpy(float)
    n = len(d)
    assert n == 5000 and d.id.is_unique and np.isfinite(y).all()
    inputs = [train]
    for p in ('p22', 'p25', 'p25bis', 'p29'):
        path = ROOT / f'research/campagne_{p}/run_info.json'
        info = json.loads(path.read_text(encoding='utf-8'))
        assert info['train_sha256'] == sha(train)
        inputs.append(path)
    p26 = load('research/campagne_p26/oof_aligned.npz')
    bis = load('research/campagne_p25bis/oof_aligned.npz')
    p29 = load('research/campagne_p30/p29_secondary_oof.npz')
    inputs += [ROOT / p for p in ('research/campagne_p26/oof_aligned.npz',
        'research/campagne_p25bis/oof_aligned.npz', 'research/campagne_p30/p29_secondary_oof.npz',
        'research/submission9/manifest.json', 'research/submission9/CONTROLE_AVANT_ENVOI.md')]
    for manifest in ('research/campagne_p30/manifest.json', 'research/submission9/manifest.json'):
        record = json.loads((ROOT/manifest).read_text(encoding='utf-8'))
        for path, expected in record['sha256'].items():
            assert sha(ROOT/path) == expected, f'Archive mismatch: {path}'
        inputs.append(ROOT/manifest)
    historical = json.loads((ROOT/'research/campagne_p26/results.json').read_text(encoding='utf-8'))
    for path, expected in historical['input_sha256'].items():
        assert sha(ROOT/path) == expected, f'P26 input mismatch: {path}'
    bis_info = json.loads((ROOT/'research/campagne_p25bis/run_info.json').read_text(encoding='utf-8'))
    assert sha(ROOT/'research/campagne_p25bis/resume.py') == bis_info['script_sha256']
    archive = json.loads((ROOT/'research/campagne_p30/archive_p29.json').read_text(encoding='utf-8'))
    assert archive['aligned_sha256'] == sha(ROOT/'research/campagne_p30/p29_secondary_oof.npz')
    idx = np.arange(n)
    for z in (p26, bis, p29):
        assert np.array_equal(z['idx'], idx)
        assert np.array_equal(z['fold'], p26['fold'])
    s8 = p26['s8']; p22 = np.empty(n); mass = np.empty(n); trunc = np.empty(n)
    for f, (_, iv) in enumerate(KFold(5, shuffle=True, random_state=220319).split(d), 1):
        assert np.array_equal(np.flatnonzero(p26['fold'] == f), np.sort(iv))
        for campaign, key in [('p22', 'shared'), ('p29', 'censored_split')]:
            path = f'research/campagne_{campaign}/fold_{f}.npz'
            z = load(path); inputs.append(ROOT/path)
            assert np.array_equal(z['idx'], iv) and np.array_equal(z['s8'], s8[iv])
            if campaign == 'p22':
                p22[iv] = z[key]
            else:
                assert np.array_equal(z['p22'], p22[iv])
                mass[iv] = z[key]; trunc[iv] = z['truncated']
                assert np.array_equal(z['s9'], .75*s8[iv]+.25*p22[iv])
        path = f'research/campagne_p25bis/final_fold_{f}.npz'
        z = load(path); inputs.append(ROOT/path)
        assert np.array_equal(z['idx'], iv) and np.array_equal(z['s8'], s8[iv])
        assert np.array_equal(z['selected'], bis['selected'][iv])
    s9 = .75*s8+.25*p22
    adaptive = .5*s8+.25*p22+.25*bis['selected']
    assert np.allclose(adaptive, p26['s8_p22_p25bis'], rtol=0, atol=2e-15)
    assert np.array_equal(s9, p29['s9'])
    assert np.array_equal(mass, p29['censored_split']) and np.array_equal(trunc, p29['truncated'])
    assert np.array_equal(.75*s8+.25*mass, p29['mix_cs'])
    assert np.array_equal(.75*s8+.25*trunc, p29['mix_t'])
    # Each row is a mixture of elementary branches, in the order below.
    branches = dict(s8=s8, p22=p22, bis=bis['selected'], mass=mass, trunc=trunc)
    weights = {
        's9': [.75,.25,0,0,0], 'p26_adaptive': [.5,.25,.25,0,0],
        'p25bis_selected': [0,0,1,0,0], 'p29_mass': [0,0,0,1,0], 'p29_truncated': [0,0,0,0,1],
        's9_75_mass_25': [.5625,.1875,0,.25,0], 's9_50_mass_50': [.375,.125,0,.5,0],
        's9_75_trunc_25': [.5625,.1875,0,0,.25],
        's9_50_mass_25_trunc_25': [.375,.125,0,.25,.25],
        's9_75_p26_25': [.6875,.25,.0625,0,0],
        'historic_mass': [.75,0,0,.25,0], 'historic_trunc': [.75,0,0,0,.25],
    }
    pred = {k: np.asarray(w) @ np.stack(list(branches.values())) for k,w in weights.items()}
    assert all(np.isfinite(v).all() for v in pred.values())
    fold = p26['fold']; loss = {k: abs(y-v) for k,v in pred.items()}
    names = list(pred)[1:]; gains = np.column_stack([loss['s9']-loss[k] for k in names])
    codes, sellers = pd.factorize(d.seller_id.astype(str)); ns = len(sellers)
    counts = np.bincount(codes, minlength=ns)
    sums = np.column_stack([np.bincount(codes, weights=gains[:,j], minlength=ns) for j in range(len(names))])
    rng = np.random.default_rng(310320); boot = np.empty((5000,len(names)))
    for i in range(0,5000,50):
        draw = rng.integers(0,ns,size=(50,ns))
        boot[i:i+50] = sums[draw].sum(axis=1)/counts[draw].sum(axis=1)[:,None]
    critical = norm.ppf(1-.05/(2*len(names))); se = boot.std(axis=0,ddof=1)
    scores = {}; contrasts = {}
    for k in pred:
        scores[k] = dict(mae=float(loss[k].mean()),fold_mae=[float(loss[k][fold==f].mean()) for f in range(1,6)])
    for j,k in enumerate(names):
        g = gains[:,j]; mu = float(g.mean()); fg = [float(g[fold==f].mean()) for f in range(1,6)]
        ci = [float(mu-critical*se[j]),float(mu+critical*se[j])]
        favorable = sum(v > 1e-10 for v in fg)  # ignore floating-point equality
        contrasts[k] = dict(gain=mu,fold_gains=fg,favorable_folds=favorable,
                            corrected_ci=ci,selected=bool(mu>=.03 and favorable>=4 and ci[0]>0))
    pairwise = {}
    for a,pa in pred.items():
        pairwise[a] = {}
        for b,pb in pred.items():
            ra,rb=y-pa,y-pb
            pairwise[a][b]=dict(correlation=float(np.corrcoef(ra,rb)[0,1]),
                opposite_sign=float(np.mean(ra*rb<0)),both_abs_gt_5=float(np.mean((abs(ra)>5)&(abs(rb)>5))),
                both_same_sign=float(np.mean(ra*rb>0)))
    masks={'all':np.ones(n,bool),'firm':d.price_firm.eq(1),'flex':d.price_firm.eq(0),
        'dealer':d.seller_type.eq('dealer'),'private':d.seller_type.eq('private'),
        'old':d.reg_year.le(2011),'km_missing':d.km.isna(),'km_known':d.km.notna(),
        'old_flex_missing':d.reg_year.le(2011)&d.price_firm.eq(0)&d.km.isna()}
    rows=[]
    for group,mask in masks.items():
        mask=np.asarray(mask,bool)
        if not mask.any(): continue
        for k in pred:
            rows.append(dict(segment=group,model=k,n=int(mask.sum()),mae=float(loss[k][mask].mean()),
                gain_s9=float((loss['s9'][mask]-loss[k][mask]).mean())))
    pd.DataFrame(rows).to_csv(OUT/'segments.csv',index=False)
    ablation={}
    for k,w in weights.items():
        ablation[k]={}
        for j,v in enumerate(w):
            if 0<v<1:
                w2=np.array(w); w2[j]=0; w2=w2/w2.sum()
                without=w2 @ np.stack(list(branches.values()))
                ablation[k][list(branches)[j]]=float(abs(y-without).mean()-loss[k].mean())
    result=dict(seed=220319,rows=n,weights={k:dict(zip(branches,w)) for k,w in weights.items()},
        scores=scores,contrasts=contrasts,pairwise=pairwise,leave_one_branch_out_gain=ablation,
        bootstrap=dict(draws=5000,seed=310320,clusters=ns,contrasts=len(names),critical=float(critical),
                       method='seller cluster paired bootstrap SE, normal Bonferroni'),
        input_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(set(inputs))},
        seconds=time.perf_counter()-start)
    np.savez_compressed(OUT/'oof_aligned.npz',idx=idx,id=d.id.to_numpy(dtype=str),fold=fold,**pred)
    (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(dict(scores={k:v['mae'] for k,v in scores.items()},contrasts=contrasts,seconds=result['seconds']),indent=2))


if __name__ == '__main__':
    main()
