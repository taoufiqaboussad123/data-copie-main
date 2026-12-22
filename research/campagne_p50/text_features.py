"""Représentations de version apprises sur le train du pli."""
from collections import Counter
import re
import unicodedata
import numpy as np
import pandas as pd
from research.campagne_p34.technical import extract, TECH, COH


def normalize(value):
    return '' if pd.isna(value) else ' '.join(unicodedata.normalize('NFKC',str(value)).casefold().split())


def fragments(d):
    words=lambda s:re.findall(r'[^\W_]+',s,flags=re.UNICODE)
    result=[]
    for row in d[['version','make','model']].itertuples(index=False):
        boiler=set(words(normalize(row.make))+words(normalize(row.model)))
        terms=[w for w in words(normalize(row.version)) if w not in boiler]
        s=' '.join(terms)
        result.append((set(s[i:i+3] for i in range(len(s)-2)),set(terms)))
    return result


def vocabulary(rows,kind,cap):
    counts=Counter(token for row in rows for token in row[kind])
    return [t for t,n in sorted(counts.items(),key=lambda item:(-item[1],item[0])) if n>=10][:cap]


def matrix(rows,kind,vocab):
    return np.array([[float(token in row[kind]) for token in vocab] for row in rows])


def diagnostic(train,query):
    a,b=fragments(train),fragments(query)
    out={}
    for kind,cap,name in ((0,64,'trigrams'),(1,40,'terms')):
        vocab=vocabulary(a,kind,cap)
        present=query.version.notna().to_numpy()
        covered=matrix(b,kind,vocab).sum(axis=1)>0
        out[name]=dict(vocabulary=len(vocab),present=int(present.sum()),
                       covered=int((present&covered).sum()))
    tech=extract(train)
    out['technical']={c:int(tech[c].notna().sum()) for c in ('txt_engine','txt_doors','txt_power')}
    return out


def blocks(train,query):
    a,b=fragments(train),fragments(query)
    out={}
    for kind,cap,name in ((0,64,'trigrams'),(1,40,'terms')):
        vocab=vocabulary(a,kind,cap)
        out[name]=(matrix(a,kind,vocab),matrix(b,kind,vocab))
    return out,(extract(train)[TECH+COH],extract(query)[TECH+COH])
