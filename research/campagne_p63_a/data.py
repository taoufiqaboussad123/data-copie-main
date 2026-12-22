"""Prétraitement local du pilote P63-A. Aucun accès au test officiel."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
SHA='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
CAT=['make','model','version','gearbox','fuel','body_type','color','origin',
     'service_history','city','seller_type']
NUM=['reg_year','km','engine_l','fiscal_power','seats','doors','price_mad',
     'price_firm','first_owner','lat','lon','post_month','ad_weekday','ad_hour',
     'seller_n_ads','seller_since_months','phone_verified','n_photos','title_length','desc_length']


def load():
    path=ROOT/'data/train.csv'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==SHA
    header=pd.read_csv(path,nrows=0).columns
    options=[c for c in header if c.startswith('opt_')]
    cols=CAT+NUM+options+['id','seller_id','discount']
    assert 'n_messages' not in cols
    d=pd.read_csv(path,usecols=cols,dtype={'id':str,'seller_id':str})
    return d,options


def outer_split(n,seed,fold):
    # Même permutation que KFold(shuffle=True, random_state=seed).
    blocks=np.array_split(np.random.RandomState(seed).permutation(n),5)
    val=np.sort(blocks[fold-1]); train=np.setdiff1d(np.arange(n),val)
    return train,val


def inner_split(train,seed,fraction):
    order=np.random.RandomState(seed).permutation(train)
    n=int(np.ceil(len(order)*fraction))
    return np.sort(order[n:]),np.sort(order[:n])


class Encoder:
    def __init__(self,options,min_count):
        self.numeric=NUM+options; self.min_count=min_count

    def numbers(self,d):
        a=d[self.numeric].apply(pd.to_numeric,errors='coerce').to_numpy(float)
        for col,limit,factor in [('price_mad',1000,1000),('engine_l',10,.001)]:
            j=self.numeric.index(col)
            mask=a[:,j]<limit if col=='price_mad' else a[:,j]>limit
            a[mask,j]*=factor
        a[~np.isfinite(a)]=np.nan
        return a

    def fit(self,d):
        a=self.numbers(d)
        self.median=np.array([np.nanmedian(c) if np.isfinite(c).any() else 0 for c in a.T])
        filled=np.where(np.isnan(a),self.median,a)
        self.mean=filled.mean(0); self.std=filled.std(0)
        self.std=np.where(self.std>1e-8,self.std,1)
        self.vocab={}
        for c in CAT:
            counts=d[c].dropna().astype(str).value_counts()
            self.vocab[c]={v:i+2 for i,v in enumerate(sorted(counts[counts>=self.min_count].index))}
        return self

    def transform(self,d):
        a=self.numbers(d); missing=np.isnan(a)
        a=np.clip((np.where(missing,self.median,a)-self.mean)/self.std,-8,8)
        # Les indicateurs de manque sont des variables numériques supplémentaires.
        a=np.concatenate([a,missing.astype(float)],axis=1).astype('float32')
        cats=[]
        for c in CAT:
            s=d[c]; vals=s.fillna('').astype(str).map(self.vocab[c]).fillna(0).to_numpy(dtype='int64',copy=True)
            vals[s.isna().to_numpy()]=1; cats.append(vals)
        return a,np.column_stack(cats)

    def state(self):
        return dict(numeric=self.numeric,categorical=CAT,median=self.median.tolist(),mean=self.mean.tolist(),
                    std=self.std.tolist(),vocab=self.vocab,min_count=self.min_count)
