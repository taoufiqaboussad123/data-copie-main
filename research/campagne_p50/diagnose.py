"""Diagnostic de couverture, sans entraînement."""
from research.campagne_p44.run import ROOT, CPU
from .text_features import diagnostic
from pathlib import Path
import hashlib
import json
import pandas as pd
from sklearn.model_selection import KFold, train_test_split

OUT=Path(__file__).resolve().parent
path=ROOT/'data/train.csv'
assert hashlib.sha256(path.read_bytes()).hexdigest()=='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
d=pd.read_csv(path,usecols=lambda c:c!='n_messages')
results=[]
for fold,(it,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1):
    a,b=train_test_split(it,test_size=.2,random_state=500050+fold)
    results.append(dict(fold=fold,**diagnostic(d.iloc[a],d.iloc[b])))
go=all(r[k]['vocabulary']>=20 and r[k]['covered']>=.5*r[k]['present']
       for r in results for k in ('trigrams','terms'))
(OUT/'diagnostic.json').write_text(json.dumps(dict(go=go,folds=results),indent=2),encoding='utf8')
print('Diagnostic',go,[(r['fold'],r['trigrams'],r['terms']) for r in results])
