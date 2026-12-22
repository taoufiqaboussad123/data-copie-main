"""P61 : diagnostic descriptif des paires, sans apprentissage."""
import json
import hashlib
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent


def norm(s):
    return (s.fillna('').astype(str).str.normalize('NFKD')
            .str.encode('ascii', errors='ignore').str.decode('ascii')
            .str.lower().str.replace(r'[^a-z0-9]+', ' ', regex=True).str.strip())


def symcorr(x, y):
    if len(x)<3: return None
    m = (x.mean() + y.mean()) / 2
    v = ((x*x).mean() + (y*y).mean()) / 2 - m*m
    return float(np.clip(((x*y).mean() - m*m) / v,-1,1)) if v > 1e-12 else None


def pair_stats(i, j, y, residual, sellers, evaluate=True):
    if not len(i): return {'pairs': 0}
    result = dict(pairs=len(i), ads=int(len(np.unique(np.r_[i,j]))),
                  sellers=int(len(np.unique(np.r_[sellers[i],sellers[j]]))),
                  same_seller=int((sellers[i] == sellers[j]).sum()))
    if not evaluate: return result
    for name, v in [('discount', y), ('residual', residual)]:
        diff = abs(v[i]-v[j]); a, b = v[i], v[j]
        result[name] = dict(mean_abs=float(diff.mean()), median_abs=float(np.median(diff)),
            p90_abs=float(np.quantile(diff,.9)), correlation=symcorr(a,b),
            exact_equal=float((diff < 1e-8).mean()),
            sign_agreement=float((np.sign(np.round(a,6)) == np.sign(np.round(b,6))).mean()))
    return result


def matched_ci(a, b, c, values, sellers):
    # Les composantes relient les vendeurs des trois annonces de chaque contraste.
    if not len(a): return None
    parent = {}
    def root(x):
        parent.setdefault(x,x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for i,j,k in zip(a,b,c):
        u = root(sellers[i]); v = root(sellers[j]); parent[v] = u
        u = root(sellers[i]); v = root(sellers[k]); parent[v] = u
    labels = [root(sellers[i]) for i in a]
    _, codes = np.unique(labels, return_inverse=True)
    counts = np.bincount(codes); n = len(counts)
    delta = abs(values[a]-values[c])-abs(values[a]-values[b])
    result = dict(mean_control_minus_strict=float(delta.mean()), components=n,
                  largest_component_share=float(counts.max()/len(a)), ci95=None)
    if n >= 10 and counts.max()/len(a) <= .25:
        sums = np.bincount(codes, weights=delta); rng = np.random.default_rng(610061)
        draws = []
        for _ in range(40):
            ix = rng.integers(0,n,size=(50,n))
            draws.extend(sums[ix].sum(1)/counts[ix].sum(1))
        result['ci95'] = np.quantile(draws,[.025,.975]).tolist()
    return result


def main():
    start = time.perf_counter()
    path = ROOT/'data/train.csv'
    train_sha=hashlib.sha256(path.read_bytes()).hexdigest()
    assert train_sha=='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
    header = pd.read_csv(path,nrows=0).columns
    opts = [c for c in header if c.startswith('opt_')]
    cols = ['id','make','model','version','reg_year','km','engine_l','fuel','gearbox',
            'price_mad','price_firm','city','lat','lon','seller_id','discount']+opts
    d = pd.read_csv(path,usecols=cols,dtype={'id':str,'seller_id':str})
    with np.load(ROOT/'research/campagne_p45/oof_aligned.npz',allow_pickle=False) as z:
        assert np.array_equal(d.id.to_numpy(), z['id'])
        fold = z['fold'].copy(); pred = z['adaptive'].copy()
    assert len(d)==5000 and np.isfinite(pred).all()
    # Le regroupement et tous les critères de lien ignorent discount et pred.
    text = {c:norm(d[c]).to_numpy() for c in ['make','model','version','fuel','gearbox','city']}
    km = d.km.to_numpy(float); engine = d.engine_l.to_numpy(float)
    engine = np.where(engine>10,engine/1000,engine)
    price = d.price_mad.to_numpy(float); price = np.where(price<1000,price*1000,price)
    lat = np.deg2rad(d.lat.to_numpy(float)); lon = np.deg2rad(d.lon.to_numpy(float))
    seller = d.seller_id.fillna('__missing__').to_numpy(str)
    equipment = d[opts].apply(pd.to_numeric,errors='coerce').fillna(-1).to_numpy(float)
    valid_key = (text['make']!='') & (text['model']!='') & d.reg_year.notna().to_numpy()
    groups = d.loc[valid_key].groupby(['make','model','reg_year'],dropna=False).indices
    # groupby.indices est relatif au sous-ensemble sélectionné.
    valid_indices = np.flatnonzero(valid_key)
    blocks = []
    for positions in groups.values():
        ix = valid_indices[positions]
        if len(ix)>1:
            u,v = np.triu_indices(len(ix),1); blocks.append((ix[u],ix[v]))
    i = np.concatenate([b[0] for b in blocks]); j = np.concatenate([b[1] for b in blocks])
    def equal(c): return (text[c][i]!='') & (text[c][i]==text[c][j])
    dk = abs(km[i]-km[j]); dp = np.full(len(i),np.inf)
    okp = (price[i]>0)&(price[j]>0)&np.isfinite(price[i])&np.isfinite(price[j])
    dp[okp] = np.exp(abs(np.log(price[i[okp]]/price[j[okp]])))-1
    h = np.sin((lat[i]-lat[j])/2)**2 + np.cos(lat[i])*np.cos(lat[j])*np.sin((lon[i]-lon[j])/2)**2
    dg = 6371*2*np.arcsin(np.sqrt(np.clip(h,0,1)))
    common = (equipment[i]>=0)&(equipment[j]>=0)
    nopt = common.sum(1); disagreements = ((equipment[i]!=equipment[j]) & common).sum(1)
    technical = equal('version') & equal('fuel') & equal('gearbox') & equal('city')
    technical &= np.isfinite(engine[i]) & np.isfinite(engine[j]) & (abs(engine[i]-engine[j])<=.05+1e-9)
    engine_match = np.isfinite(engine[i]) & np.isfinite(engine[j]) & (abs(engine[i]-engine[j])<=.05+1e-9)
    stages = [('base',np.ones(len(i),bool)),('version',equal('version')),
              ('fuel_gear',equal('fuel') & equal('gearbox')),('version_fuel_gear',equal('version') & equal('fuel') & equal('gearbox')),
              ('technical',technical),('technical_price',technical & (dp<=.03+1e-9)),
              ('technical_price_geo',technical & (dp<=.03+1e-9) & (dg<=1)),
              ('technical_price_geo_options',technical & (dp<=.03+1e-9) & (dg<=1) & (nopt>=8) & (disagreements<=1)),
              ('strict',technical & (dp<=.03+1e-9) & (dg<=1) & (nopt>=8) & (disagreements<=1) & np.isfinite(dk) & (dk<=500))]
    funnel = {name:int(mask.sum()) for name,mask in stages}
    technical &= (dp<=.03+1e-9) & (dg<=1) & (nopt>=8) & (disagreements<=1)
    strict = technical & np.isfinite(dk) & (dk<=500)
    possible = technical & (~np.isfinite(km[i]) | ~np.isfinite(km[j]))
    no_version = (equal('fuel') & equal('gearbox') & equal('city') & engine_match &
                  (dp<=.03+1e-9) & (dg<=1) & (nopt>=8) & (disagreements<=1) & (dk<=500))
    relaxed = ((technical) & (dp<=.10+1e-9) & (dg<=5) & (nopt>=4) &
               (disagreements<=2) & np.isfinite(dk) & (dk<=2000))
    near = (equal('fuel') & equal('gearbox') & equal('city') & engine_match &
            (dp<=.10+1e-9) & (dg<=5) & np.isfinite(dk) & (dk<=2000))
    tiers = {'strict':strict, 'relaxed_posthoc':relaxed, 'no_version_posthoc':no_version,
             'near_no_text_posthoc':near}
    samefold = fold[i]==fold[j]; flexible = d.price_firm.to_numpy()==0
    # Contrôles sur les mêmes classes de distances et la même annonce ancre.
    kb = np.searchsorted([500,2000,10000],dk,side='left')
    pb = np.searchsorted([.01+1e-9,.03+1e-9,.10+1e-9],dp,side='left')
    gb = np.searchsorted([.1,1,5],dg,side='left')
    sr = seller[i]==seller[j]
    pool = samefold & ~(strict | relaxed | no_version | near) & equal('fuel') & equal('gearbox') & equal('city')
    pool &= np.isfinite(dk)&np.isfinite(dp)&np.isfinite(dg)
    lookup = defaultdict(list)
    firm = d.price_firm.to_numpy()
    for t in np.flatnonzero(pool):
        for anchor, other in [(i[t],j[t]),(j[t],i[t])]:
            key=(int(anchor),bool(sr[t]),int(kb[t]),int(pb[t]),int(gb[t]),int(firm[other]))
            lookup[key].append((int(t),int(other)))
    matched_indices={}
    for tier,mask in tiers.items():
        aa=[]; bb=[]; cc=[]
        for t in np.flatnonzero(mask & samefold):
            options=[]
            for anchor, other in [(i[t],j[t]),(j[t],i[t])]:
                key=(int(anchor),bool(sr[t]),int(kb[t]),int(pb[t]),int(gb[t]),int(firm[other]))
                for q, control in lookup.get(key,[]):
                    score=abs(dk[q]-dk[t])/10000 + abs(dp[q]-dp[t]) + abs(dg[q]-dg[t])/5
                    options.append((float(score),int(anchor),int(other),control))
            if options:
                _,a,b,c=min(options); aa.append(a); bb.append(b); cc.append(c)
        matched_indices[tier]=[np.array(x,dtype=int) for x in (aa,bb,cc)]
    # À partir d'ici seulement, lecture des cibles pour les statistiques descriptives.
    y=d.discount.to_numpy(float); residual=y-pred
    summaries={}
    for label, mask in [('strict_all',strict),('possible_km_missing',possible),
                         ('strict_same_fold',strict & samefold),
                         ('strict_same_fold_flexible',strict & samefold & flexible[i] & flexible[j])]:
        summaries[label]=pair_stats(i[mask],j[mask],y,residual,seller,
                                   evaluate=label.startswith('strict_same_fold'))
    matches={}; tier_stats={}
    for tier,mask in tiers.items():
        a,b,c=matched_indices[tier]
        tier_stats[tier]=dict(all=pair_stats(i[mask],j[mask],y,residual,seller,evaluate=False),
            same_fold=pair_stats(i[mask&samefold],j[mask&samefold],y,residual,seller),
            flexible_same_fold=pair_stats(i[mask&samefold&flexible[i]&flexible[j]],
                j[mask&samefold&flexible[i]&flexible[j]],y,residual,seller))
        matches[tier]={}
        for label, sub in [('all',np.ones(len(a),bool)),('flexible',flexible[a]&flexible[b]&flexible[c]),
                             ('same_seller',seller[a]==seller[b]),('different_seller',seller[a]!=seller[b])]:
            x,u,v=a[sub],b[sub],c[sub]
            matches[tier][label]=dict(n=len(x),link=pair_stats(x,u,y,residual,seller),
                control=pair_stats(x,v,y,residual,seller),
                unique_control_pairs=len(set(tuple(sorted((int(p),int(q)))) for p,q in zip(x,v))),
                discount_contrast=matched_ci(x,u,v,y,seller),residual_contrast=matched_ci(x,u,v,residual,seller))
    # Comparaison exploratoire élargie, sans appariement obligatoire sur une ancre.
    # Elle inclut les plis différents et n'est pas une validation prédictive.
    strata=defaultdict(list)
    eligible = equal('fuel') & equal('gearbox') & equal('city') & np.isfinite(dk)&np.isfinite(dp)&np.isfinite(dg)
    def stratum(t):
        return (text['make'][i[t]],text['model'][i[t]],int(d.reg_year.iloc[i[t]]),
                bool(sr[t]),bool(samefold[t]),
                tuple(sorted((int(firm[i[t]]),int(firm[j[t]])))))
    for t in np.flatnonzero(eligible & ~near & (dk<=30000) & (dp<=.30) & (dg<=20)):
        strata[stratum(t)].append(int(t))
    links=[]; controls=[]
    for t in np.flatnonzero(near):
        candidates=strata.get(stratum(t),[])
        if not candidates: continue
        def score(q):
            shared = bool(i[t] in (i[q],j[q]) or j[t] in (i[q],j[q]))
            return (0 if shared else 1, abs(dk[q]-dk[t])/10000 + abs(dp[q]-dp[t]) + abs(dg[q]-dg[t])/5, q)
        links.append(int(t)); controls.append(min(candidates,key=score))
    links=np.array(links,dtype=int); controls=np.array(controls,dtype=int)
    secondary=dict(warning='Includes cross-fold pairs; S11 may have trained on the counterpart target. Descriptive only.',
        near_all=pair_stats(i[near],j[near],y,residual,seller), matched=len(links),
        unique_control_pairs=int(len(np.unique(controls))),
        shared_anchor=int(sum(i[t] in (i[q],j[q]) or j[t] in (i[q],j[q]) for t,q in zip(links,controls))))
    if len(links):
        secondary['links']=pair_stats(i[links],j[links],y,residual,seller)
        secondary['controls']=pair_stats(i[controls],j[controls],y,residual,seller)
        secondary['mean_distances_links']=dict(km=float(dk[links].mean()),price_fraction=float(dp[links].mean()),geo_km=float(dg[links].mean()))
        secondary['mean_distances_controls']=dict(km=float(dk[controls].mean()),price_fraction=float(dp[controls].mean()),geo_km=float(dg[controls].mean()))
    comparable = (equal('fuel') & equal('gearbox') & engine_match & ~near & ~sr &
                  np.isfinite(dk) & (dk<=30000) & (dp<=.30))
    cohorts={}
    for label, mask in [('all',np.ones(len(i),bool)),('same_fold',samefold),('different_folds',~samefold),
                        ('flexible_same_fold',samefold & flexible[i] & flexible[j]),
                        ('flexible_different_folds',~samefold & flexible[i] & flexible[j])]:
        cohorts[label]={}
        for name,subset in [('near',near & ~sr),('comparable',comparable)]:
            m=mask & subset
            cohorts[label][name]=pair_stats(i[m],j[m],y,residual,seller)
    result=dict(rows=len(d),base_pairs=len(i),funnel=funnel,strict_pairs=int(strict.sum()),
                possible_pairs=int(possible.sum()),strict_same_fold=int((strict&samefold).sum()),
                tiers=tier_stats,matched=matches,secondary_exploratory=secondary,
                descriptive_cohorts=cohorts,train_sha256=train_sha,
                seconds=time.perf_counter()-start,training_runs=0)
    (OUT/'results.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
    print(json.dumps({k:result[k] for k in ['rows','base_pairs','strict_pairs','possible_pairs','strict_same_fold','seconds']}))


if __name__=='__main__': main()
