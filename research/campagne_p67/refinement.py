"""Additional descriptive controls and local historical inventory. No fitting."""
from pathlib import Path
import json, re, unicodedata
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from audit import ROOT, OUT, normalized, grid, mode_check

def adjusted(z,flag,strata):
    z=z.copy(); z['flag']=flag
    diffs=[]; weights=[]
    for _,g in z.groupby(strata,observed=True):
        a=g.loc[g.flag,'discount']; b=g.loc[~g.flag,'discount']
        if min(len(a),len(b))>=5:
            diffs.append(float(a.median()-b.median())); weights.append(min(len(a),len(b)))
    return dict(contrast=float(np.average(diffs,weights=weights)) if weights else None,
                matched_weight=int(sum(weights)),strata=len(weights))

def main():
    d=pd.read_csv(ROOT/'data/train.csv',usecols=lambda c:c!='n_messages')
    fold=np.empty(len(d),int)
    for j,(_,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1): fold[iv]=j
    d['fold']=fold
    p,e=normalized(d); d['old']=d.reg_year.le(2011); d['km_missing']=d.km.isna()
    d['price_band']=pd.qcut(p,4,duplicates='drop').astype(str)
    flag=np.isin(grid(p),['10000','1000']); strata=['price_firm','seller_type','old','km_missing']
    controls={}
    for name,cols in [('base',strata),('prix',strata+['price_band']),('prix_ville',strata+['price_band','city'])]:
        controls[name]={'all':adjusted(d,flag,cols),
            'folds':[adjusted(g,flag[g.index],cols) for _,g in d.groupby('fold')]}
    lexical={}
    for col in ['seller_type','price_firm','city']:
        lexical[col]=[{str(k):v for k,v in row.items()} for row in
            pd.crosstab(d[col],flag).to_dict('records')]
    ebin=pd.Series(np.rint(e*10).astype(int)).astype(str)
    keys=pd.DataFrame({'engine':ebin,'fuel':d.fuel.fillna('__NA__'),'fiscal':d.fiscal_power.astype(str)})
    tab=pd.crosstab(keys[['engine','fuel']].agg('|'.join,axis=1),keys.fiscal)
    counts=tab.sum(axis=1); purity=tab.max(axis=1)/counts
    support=dict(keys=len(tab),keys_at_least_20=int((counts>=20).sum()),
        rows_at_least_20=int(counts[counts>=20].sum()),
        keys_purity_80=int(((counts>=20)&(purity>=.8)).sum()),
        max_purity_at_least_20=float(purity[counts>=20].max()) if (counts>=20).any() else None)
    seller={}
    for col in ['seller_type','city','phone_verified','seller_since_months','seller_n_ads']:
        g=d.groupby('seller_id')[col].nunique(dropna=False); sizes=d.groupby('seller_id').size()
        seller[col]=dict(repeated_sellers=int((sizes>=2).sum()),
            inconsistent_sellers=int(((g>1)&(sizes>=2)).sum()),
            rows_in_inconsistent_sellers=int(sizes[(g>1)&(sizes>=2)].sum()))
    # Search published historical narrative, distinguishing mentions from execution.
    terms={
        'prix_arrondi':r'(arrond\w*|granular\w*|precision|round\w*|digits?)\s.{0,55}(prix|price)|(?:prix|price)\s.{0,55}(arrond\w*|granular\w*|precision|round\w*|digits?)',
        'coherence_technique':r'coherence|cylindree|fiscale|version',
        'absences':r'manqu\w*|missing|absent',
        'vendeur':r'vendeur|seller',
        'equipement':r'equipement|option'}
    def clean(s): return ''.join(c for c in unicodedata.normalize('NFD',s.lower()) if unicodedata.category(c)!='Mn')
    hits={k:[] for k in terms}; docs=[]
    paths=[ROOT/'research/HANDOVER.md']
    for folder in (ROOT/'research').iterdir():
        if folder.is_dir() and folder.name.startswith('campagne_') and folder!=OUT:
            paths.extend(p for p in folder.glob('*.md') if p.name.upper() in
                         ['BILAN.MD','SYNTHESE.MD','RAPPORT.MD','CLOTURE.MD','PROTOCOLE.MD','PLAN.MD'])
    for path in sorted(set(paths)):
        text=clean(path.read_text(encoding='utf8',errors='replace')); docs.append(path.relative_to(ROOT).as_posix())
        for label,pattern in terms.items():
            m=re.search(pattern,text)
            if m: hits[label].append(dict(path=path.relative_to(ROOT).as_posix(),excerpt=text[max(0,m.start()-45):m.end()+60]))
    result=dict(price_grid_controls=controls,price_grid_crosstabs=lexical,engine_fiscal_support=support,
                seller_consistency=seller,historical_documents_scanned=len(docs),historical_mentions=hits)
    (OUT/'refinement.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k not in ['historical_mentions','price_grid_crosstabs']},indent=2))
    print('price rounding historical mentions',json.dumps(hits['prix_arrondi'],ensure_ascii=False))

if __name__=='__main__': main()
