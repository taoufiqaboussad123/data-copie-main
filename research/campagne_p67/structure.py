"""Additional raw structural counts, without fitting or target use."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
d=pd.read_csv(ROOT/'data/train.csv',usecols=lambda c:c not in ('discount','n_messages'))
test=pd.read_csv(ROOT/'data/test.csv',usecols=lambda c:c not in ('discount','n_messages'))
cols=[c for c in d if c!='id']
miss=d[cols].isna()
pairs=[]
for i,a in enumerate(cols):
    for b in cols[i+1:]:
        na=int(miss[a].sum()); nb=int(miss[b].sum()); both=int((miss[a]&miss[b]).sum())
        if na and nb:
            pairs.append(dict(a=a,b=b,a_missing=na,b_missing=nb,both=both,
                jaccard=both/(na+nb-both),a_implies_b=both/na,b_implies_a=both/nb))
pd.DataFrame(pairs).sort_values('jaccard',ascending=False).to_csv(OUT/'missing_pairs.csv',index=False)
opts=[c for c in d if c.startswith('opt_')]; op=[]
for i,a in enumerate(opts):
    for b in opts[i+1:]:
        x=d[a].eq(1); y=d[b].eq(1); both=int((x&y).sum()); union=int((x|y).sum())
        op.append(dict(a=a,b=b,both=both,union=union,jaccard=both/union if union else 0,
                       disagreements=int((x!=y).sum())))
pd.DataFrame(op).sort_values('jaccard',ascending=False).to_csv(OUT/'option_pairs.csv',index=False)
info={}
for name,f in [('train',d),('test',test)]:
    info[name]={'rows':len(f),'raw_price_under_1000':int(f.price_mad.lt(1000).sum()),
        'raw_engine_over_10':int(f.engine_l.gt(10).sum()),
        'missing_bitmask_columns':[c for c in f if c!='id'],
        'technical_missing_patterns':int(f[['fuel','gearbox','body_type','seats','doors']].isna().drop_duplicates().shape[0])}
(OUT/'structure.json').write_text(json.dumps(info,indent=2,ensure_ascii=False),encoding='utf8')
