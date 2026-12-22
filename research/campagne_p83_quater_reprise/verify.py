"""Contrôles finaux sans apprentissage."""
from resume import OUT,ROOT,OLD,SEEDS,DONE,check,sha,name,write
import sys
sys.path.insert(0,str(ROOT))
from research.campagne_p83_quater import run as q
import json
np=q.np
check()
d=q.load()
result=json.loads((OUT/'results.json').read_text(encoding='utf8'))
assert result['criteria_passed'] == (
    all(result['comparisons'][f'{s}_S11_T4']['gain']>0 and
        result['comparisons'][f'{s}_S11_T4']['ci95_bonferroni'][0]>0 for s in SEEDS)
    and result['comparisons']['pooled_S11_T4']['ci95_bonferroni'][0]>0
    and result['favorable_folds']>=8)
for s in SEEDS:
    gains=[]
    for f,(it,iv) in enumerate(q.KFold(5,shuffle=True,random_state=s).split(d),1):
        with np.load(OUT/name(s,f),allow_pickle=False) as z:
            assert np.array_equal(z['idx'],iv) and np.array_equal(z['train_idx'],it)
            assert np.array_equal(z['id'],d.id.iloc[iv].to_numpy(dtype=str))
            for k in ('S11','T3','T4'):
                assert np.isfinite(z[k]).all() and ((z[k]>=0)&(z[k]<=100)).all()
            assert np.max(abs(z['T4']-.5*z['S11']-.5*z['T3']))<1e-10
            assert np.isfinite(z['pit_train']).all() and ((z['pit_train']>=0)&(z['pit_train']<=1)).all()
            assert ((z['neighbors']>=0)&(z['neighbors']<=20)).all()
            firm=d.price_firm.iloc[iv].eq(1).to_numpy()
            assert np.array_equal(z['S11'][firm],z['T3'][firm])
            y=d.discount.iloc[iv].to_numpy(float)
            gains.append(float((abs(y-z['S11'])-abs(y-z['T4'])).mean()))
    assert np.allclose(gains,result['seeds'][str(s)]['fold_gains'],rtol=0,atol=1e-12)
paths=[OUT/name(s,f) for s in SEEDS for f in range(1,6)]
paths += [OUT/x for x in ('results.json','MANIFESTE.md','integrite.json','resume.py','verify.py')]
write('verifications.json',dict(status='passed',folds=10,originals_unchanged=True,
    sha256={p.name:sha(p) for p in paths}))
print('10 plis contrôlés, archives initiales intactes.')
