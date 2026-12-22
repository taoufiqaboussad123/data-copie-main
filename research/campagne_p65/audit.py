"""P65: descriptive audit only. No model fitting, test targets or reserved splits."""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    train=pd.read_csv(ROOT/'data/train.csv')
    # Never load a test target, even if a future file contains one.
    test=pd.read_csv(ROOT/'data/test.csv',usecols=lambda c:c!='discount')
    rows=[]
    for col in dict.fromkeys([*train.columns,*test.columns]):
        r={'column':col}
        for name,df in [('train',train),('test',test)]:
            if col not in df:
                r.update({name+'_type':None,name+'_missing_pct':None,name+'_distinct':None})
            else:
                s=df[col]
                r.update({name+'_type':str(s.dtype),name+'_missing_pct':float(s.isna().mean()*100),
                          name+'_distinct':int(s.nunique(dropna=True))})
        rows.append(r)
    pd.DataFrame(rows).to_csv(OUT/'columns.csv',index=False,float_format='%.6f')
    with np.load(ROOT/'research/campagne_p45/oof_aligned.npz',allow_pickle=False) as z:
        assert np.array_equal(z['id'],train.id.to_numpy(dtype=str))
        pred=z['adaptive'].copy(); fold=z['fold'].copy()
    assert len(train)==5000 and train.id.is_unique and np.isfinite(pred).all()
    assert set(fold)==set(range(1,6))
    y=train.discount.to_numpy(float); residual=y-pred; error=abs(residual)
    assert abs(error.mean()-2.990841562384679)<1e-9
    x=train.copy(); x['prediction']=pred; x['residual']=residual; x['abs_error']=error; x['fold']=fold
    x['old']=x.reg_year.le(2011); x['km_missing']=x.km.isna()
    x['segment']=np.select([x.price_firm.eq(1),x.old & x.km_missing,x.km_missing,x.old],
        ['ferme','negociable_ancien_km_absent','negociable_recent_km_absent','negociable_ancien_km_present'],
        default='negociable_recent_km_present')
    x['price_band']=pd.qcut(x.price_mad,5,duplicates='drop').astype(str)
    freq=x.version.value_counts(dropna=False)
    x['version_frequency']=x.version.map(freq).fillna(0)
    x['version_group']=np.where(x.version.isna(),'absente',np.where(x.version_frequency<10,'rare_1_9','frequente_10_plus'))
    top=x.sort_values('abs_error',ascending=False,kind='stable').head(50)
    cols=['id','fold','discount','prediction','residual','abs_error','price_firm','reg_year','km',
          'seller_type','city','price_mad','make','model','version','n_photos','segment']
    top[cols].to_csv(OUT/'top50_train.csv',index=False,float_format='%.10g')
    x['in_top50']=x.index.isin(top.index)
    segments={}
    for col in ['segment','price_firm','seller_type','city','km_missing','old','price_band','version_group','fold']:
        group=[]
        for key,g in x.groupby(col,dropna=False,observed=True):
            group.append(dict(group=str(key),n=len(g),mae=float(g.abs_error.mean()),
                contribution_mae=float(g.abs_error.sum()/len(x)),
                pct_total_error=float(100*g.abs_error.sum()/error.sum()),
                top50=int(g.in_top50.sum()),mean_signed_error=float(g.residual.mean())))
        assert abs(sum(r['contribution_mae'] for r in group)-error.mean())<1e-9
        segments[col]=group
    def profile(g):
        return dict(n=len(g),mae=float(g.abs_error.mean()),total_error_pct=float(100*g.abs_error.sum()/error.sum()),
            under=int((g.residual>0).sum()),over=int((g.residual<0).sum()),equal=int((g.residual==0).sum()),
            km_missing_pct=float(g.km_missing.mean()*100),firm_pct=float(g.price_firm.mean()*100),
            median_discount=float(g.discount.median()),median_prediction=float(g.prediction.median()),
            median_price=float(g.price_mad.median()),median_year=float(g.reg_year.median()))
    result=dict(rows_train=len(train),rows_test=len(test),mae=float(error.mean()),
        top50=profile(top),all_train=profile(x),segments=segments,
        sha256={str(p.relative_to(ROOT)).replace('\\\\','/'):sha(p) for p in [ROOT/'data/train.csv',ROOT/'data/test.csv',ROOT/'research/campagne_p45/oof_aligned.npz']},
        notes=['Residual = actual minus prediction','Each segment family partitions the train separately',
               'Age flag uses reg_year <= 2011; price bands are descriptive train quintiles',
               'No test target, no new training, no confirmation partitions'])
    (OUT/'results.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf8')
    print(json.dumps({k:result[k] for k in ['mae','top50','all_train']},indent=2))

if __name__=='__main__': main()
