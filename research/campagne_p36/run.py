"""P36. Exécuter depuis la racine avec python -B -m research.campagne_p36.run."""
from . import model
from pathlib import Path
import hashlib, json, time, sys
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
START=time.perf_counter()
DEADLINE=START+1550  # réserve pour le premier pilote interrompu et les contrôles

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
def check_time():
    if time.perf_counter()>DEADLINE: raise TimeoutError('Budget P36 atteint')

def load():
    path=ROOT/'data/train.csv'
    assert sha(path)=='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
    d=pd.read_csv(path,usecols=lambda c:c!='n_messages')
    assert len(d)==5000 and d.id.is_unique and 'n_messages' not in d
    with np.load(ROOT/'research/campagne_p31/oof_aligned.npz',allow_pickle=False) as z:
        assert np.array_equal(z['id'],d.id) and np.array_equal(z['idx'],np.arange(len(d)))
        s9=z['s9'].copy(); fold=z['fold'].copy()
    for j,(it,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1):
        assert np.array_equal(np.flatnonzero(fold==j),iv)
        with np.load(ROOT/f'research/campagne_p22/fold_{j}.npz',allow_pickle=False) as z:
            assert np.array_equal(z['idx'],iv)
            assert np.max(abs(s9[iv]-.75*z['s8']-.25*z['shared']))<1e-10
    m=d.price_firm.eq(0)&d.reg_year.le(2011)&d.km.isna()
    e=abs(d.discount.to_numpy()-s9)
    audit=json.loads((ROOT/'research/campagne_p35_audit_fondamental_astra/DIAGNOSTIC.json').read_text(encoding='utf-8'))
    assert int(m.sum())==audit['segments']['ancien_neg_sans']['n']==492
    assert abs(e[m].mean()-audit['segments']['ancien_neg_sans']['mae'])<1e-10
    assert abs(e.mean()-3.0999196723445186)<1e-10
    sources=['data/train.csv','research/campagne_p31/oof_aligned.npz',
        'research/campagne_p20/run_p20a.py','research/campagne_01/validation.py',
        'kit/research_advanced_candidates.py','kit/research_four_hypotheses.py',
        'research/campagne_p35_audit_fondamental_astra/PLAN.md']
    save('audit.json',dict(n=len(d),priority_n=int(m.sum()),priority_mae=float(e[m].mean()),
        priority_loss_share=float(e[m].sum()/e.sum()),s9_mae=float(e.mean()),
        price_sources={'A':'Ridge log prix affiché, P20-A, alpha 1.5',
            'B':'Ridge log(1−remise/100), même design et alpha',
            'D':'LightGBM L1 log1p prix affiché, gap de validation.py'},
        sha256={p:sha(ROOT/p) for p in sources},reserved_seeds_used=[]))
    return d,s9,fold

def main():
    if (OUT/'run_info.json').exists() or list(OUT.glob('fold_*.npz')):
        archive=OUT/'initial_all_rows'
        if sys.argv[1:]!=['--corrected'] or not (archive/'run_info.json').exists():
            raise FileExistsError('Archives P36 présentes, utiliser une copie neuve')
        for p in [OUT/'run_info.json',*OUT.glob('fold_*.npz')]:
            if sha(p)!=sha(archive/p.name): raise ValueError('Archive initiale non identique')
    d,s9,fold=load()
    splits=list(KFold(5,shuffle=True,random_state=220319).split(d))
    ia,ib=train_test_split(splits[0][0],test_size=.2,random_state=350001)
    t=time.perf_counter()
    tr=d.iloc[ia].copy(); q=d.iloc[ib].copy(); q['discount']=np.nan
    et,eq=model.economic(tr,q,1)
    timings={}; checks={}
    for mode in ('base','noM','full'):
        check_time(); ts=time.perf_counter()
        p,info=model.fit_predict(tr,q,et,eq,mode,DEADLINE)
        assert np.isfinite(p).all() and info['gap']<=1e-4
        # La cible de requête n'est lue ni par le design ni par l'inférence.
        q2=q.copy(); q2['discount']=12345.
        des=model.Design()
        flex=tr.price_firm.eq(0).to_numpy()
        des.fit(tr.iloc[np.flatnonzero(flex)],tuple(v[flex] for v in et))
        a,b,*_=des.transform(q,eq); aa,bb,*_=des.transform(q2,eq)
        assert np.array_equal(a,aa) and np.array_equal(b,bb)
        timings[mode]=time.perf_counter()-ts
        checks[mode]={k:info[k] for k in ('iterations','gap','primal','dual','n_x','n_w')}
    pilot=time.perf_counter()-t
    # Marge de 20 %, extrapolation conservatrice sur cinq trains plus grands.
    projection=1.2*5*pilot*(4000/3200)**2
    save('pilot.json',dict(seconds=pilot,projected_remaining=projection,solver_seconds=timings,
        checks=checks,go=bool(time.perf_counter()+projection<DEADLINE)))
    print('PILOTE',round(pilot,1),'projection',round(projection,1),flush=True)
    if time.perf_counter()+projection>=DEADLINE: raise TimeoutError('Projection hors budget')
    rows=[]
    for j,(it,iv) in enumerate(splits,1):
        check_time(); ts=time.perf_counter()
        tr=d.iloc[it].copy(); q=d.iloc[iv].copy(); q['discount']=np.nan
        et,eq=model.economic(tr,q,j)
        out={}; infos={}
        for mode in ('base','noM','full'):
            check_time()
            out[mode],infos[mode]=model.fit_predict(tr,q,et,eq,mode,DEADLINE)
            assert np.isfinite(out[mode]).all()
            firm=q.price_firm.eq(1).to_numpy()
            out[mode][firm]=s9[iv][firm]
            out['blend_'+mode]=.5*s9[iv]+.5*out[mode]
        np.savez_compressed(OUT/f'fold_{j}.npz',idx=iv,s9=s9[iv],A=eq[0],B=eq[1],D=eq[2],**out)
        save(f'curves_{j}.json',infos)
        rows.append(dict(fold=j,seconds=time.perf_counter()-ts))
        print('PLI',j,round(rows[-1]['seconds'],1),flush=True)
    save('run_info.json',dict(seed=220319,seconds=time.perf_counter()-START,folds=rows,
        reserved_seeds_used=[],sha256={p:sha(OUT/p) for p in ('model.py','run.py','PROTOCOLE.md')}))

if __name__=='__main__': main()
