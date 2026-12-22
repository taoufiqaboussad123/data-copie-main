"""Diagnostic descriptif de parcimonie, sans ajustement de modèle."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import hashlib,json,time
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
SHA='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
PAIRS=[('make','model'),('model','version'),('make','city'),('model','city'),
       ('model','year_band'),('model','seller_type'),('city','seller_type'),
       ('model','km_missing'),('year_band','km_missing'),('seller_type','km_missing'),
       ('model','equipment_band'),('city','year_band'),('seller_id','model')]
def main():
    start=time.perf_counter(); path=ROOT/'data/train.csv'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==SHA
    d=pd.read_csv(path,usecols=lambda c:c!='n_messages')
    assert len(d)==5000 and d.id.is_unique and 'n_messages' not in d
    opts=[c for c in d if c.startswith('opt_')]
    d['year_band']=(d.reg_year//4*4).astype('Int64').astype(str)
    d['km_missing']=d.km.isna().astype(str)
    d['equipment_band']=(d[opts].fillna(0).sum(axis=1)//3).astype(int).astype(str)
    fields=['make','model','version','city','seller_type','seller_id','year_band','km_missing','equipment_band']
    f=d[fields].fillna('<missing>').astype(str)
    cardinal={k:dict(levels=int(f[k].nunique()),missing=int(d[k].isna().sum()),
        singleton_levels=int((f[k].value_counts()==1).sum()),
        rows_in_levels_under_5=int(f[k].map(f[k].value_counts()).lt(5).sum())) for k in fields}
    pooling={}
    for k in fields:
        vc=f[k].value_counts()
        pooling[k]={str(t):dict(rare_rows=int(vc[vc<t].sum()),
            levels_after_pool=int((vc>=t).sum()+int((vc<t).any()))) for t in (5,10)}
    equipment_patterns=int(d[opts].fillna(0).astype(int).drop_duplicates().shape[0])
    fold=np.zeros(len(d),int)
    for j,(_,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1): fold[iv]=j
    pairs=[]
    for x,y in PAIRS:
        key=pd.Series(list(zip(f[x],f[y])),dtype=object)
        counts=key.value_counts()
        row_counts=key.map(counts).to_numpy()
        unseen=rare=0
        for j in range(1,6):
            train_counts=key[fold!=j].value_counts()
            n=key[fold==j].map(train_counts).fillna(0).to_numpy()
            unseen+=int((n==0).sum()); rare+=int(((n>0)&(n<5)).sum())
        pairs.append(dict(pair=x+' × '+y,levels=int(len(counts)),
            singleton_rows=int((row_counts==1).sum()),rows_under_5=int((row_counts<5).sum()),
            oof_unseen=unseen,oof_seen_under_5=rare))
    s11=np.full(len(d),np.nan); s12=s11.copy()
    for j in range(1,6):
        with np.load(ROOT/f'research/campagne_p83_ter/fold_{j}.npz',allow_pickle=False) as z:
            ix=z['idx']; assert np.array_equal(ix,np.flatnonzero(fold==j))
            assert np.array_equal(z['id'],d.id.iloc[ix].to_numpy(dtype=str))
            s11[ix]=z['T0']; s12[ix]=z['T4']
    assert np.isfinite([s11,s12]).all()
    y=d.discount.to_numpy(float); r=y-s11; t=y-s12
    old=(d.price_firm.eq(0)&d.reg_year.le(2011)&d.km.isna()).to_numpy()
    def complement(m):
        return dict(n=int(m.sum()),s11_mae=float(abs(r[m]).mean()),s12_mae=float(abs(t[m]).mean()),
            residual_correlation=float(np.corrcoef(r[m],t[m])[0,1]),
            opposite_sign_fraction=float((r[m]*t[m]<0).mean()),
            mean_abs_prediction_difference=float(abs(s11[m]-s12[m]).mean()))
    result=dict(n=len(d),features=cardinal,pooling=pooling,equipment_columns=len(opts),
        equipment_patterns=equipment_patterns,pairs=pairs,
        development_seed=220319,complementarity_existing=dict(all=complement(np.ones(len(d),bool)),
        old_flexible_no_km=complement(old)),seconds=time.perf_counter()-start,
        no_training=True,reserved_seeds_used=[])
    (OUT/'results.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf8')
    pd.DataFrame(pairs).to_csv(OUT/'interactions.csv',index=False)
    print(json.dumps(dict(features=cardinal,complementarity=result['complementarity_existing'],
                         seconds=result['seconds']),indent=2))
if __name__=='__main__': main()
