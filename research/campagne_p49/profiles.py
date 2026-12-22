"""Profils descriptifs des trains de développement, sans sélection."""
from research.campagne_p44.run import ROOT
from pathlib import Path
import pandas as pd
from sklearn.model_selection import KFold

out=Path(__file__).resolve().parent
data=pd.read_csv(ROOT/'data/train.csv',usecols=['city','seller_type','price_firm','discount',
                                                'post_month','ad_weekday','ad_hour'])
rows=[]
for fold,(it,_) in enumerate(KFold(5,shuffle=True,random_state=220319).split(data),1):
    train=data.iloc[it].loc[lambda d:d.price_firm.eq(0)].copy()
    train['hour_bin']=(train.ad_hour//4)*4
    for field in ('post_month','ad_weekday','ad_hour','hour_bin'):
        stats=train.groupby(['city','seller_type',field]).discount.agg(['size','mean','median']).reset_index()
        stats=stats.rename(columns={field:'value'})
        stats['field']=field
        stats['fold']=fold
        rows.append(stats)
pd.concat(rows,ignore_index=True).to_csv(out/'profiles.csv',index=False)
