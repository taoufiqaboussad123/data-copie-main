"""P66 descriptive diagnosis. No estimator is fitted."""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
def price_log(d):
    p=d.price_mad.to_numpy(float)
    return np.log(np.where(p<1000,p*1000,p))

def relative_price(train, query):
    """Target-free reference fitted on train only, never query."""
    p=pd.Series(price_log(train),index=train.index)
    out=np.full(len(query),np.nan); source=np.full(len(query),'global',dtype=object)
    for cols,label in [(['make','model','reg_year'],'model_year'),(['make','model'],'model'),(['make'],'make')]:
        kt=train[cols].astype(str).agg('|'.join,axis=1)
        kq=query[cols].astype(str).agg('|'.join,axis=1)
        stats=pd.DataFrame({'k':kt.to_numpy(),'p':p.to_numpy()}).groupby('k').p.agg(['median','count'])
        ref=kq.map(stats['median']).to_numpy(float); count=kq.map(stats['count']).fillna(0).to_numpy()
        use=np.isnan(out)&(count>=10)
        out[use]=ref[use]; source[use]=label
    out[np.isnan(out)]=float(p.median())
    return price_log(query)-out,source

def main():
    path=ROOT/'data/train.csv'
    d=pd.read_csv(path,usecols=lambda c:c!='n_messages')
    assert len(d)==5000 and d.id.is_unique
    with np.load(ROOT/'research/campagne_p45/oof_aligned.npz',allow_pickle=False) as z:
        assert np.array_equal(z['id'],d.id.to_numpy(dtype=str))
        s11=z['adaptive'].copy(); fold=z['fold'].copy()
    rel=np.empty(len(d)); ref_source=np.empty(len(d),object); shared=np.empty(len(d))
    for j,(it,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1):
        assert np.array_equal(np.flatnonzero(fold==j),iv)
        rel[iv],ref_source[iv]=relative_price(d.iloc[it],d.iloc[iv])
        with np.load(ROOT/f'research/campagne_p22/fold_{j}.npz',allow_pickle=False) as z:
            assert np.array_equal(z['idx'],iv)
            shared[iv]=z['shared']
    firm=d.price_firm.eq(1).to_numpy()
    parity=float(np.max(abs(s11[firm]-.25*shared[firm])))
    assert parity<1e-9,parity
    a=d.loc[firm].copy(); a['fold']=fold[firm]; a['s11']=s11[firm]; a['shared']=shared[firm]
    a['positive']=a.discount.gt(0); a['relative_price']=rel[firm]; a['ref_source']=ref_source[firm]
    a['age_group']=np.where(a.reg_year.le(2011),'ancien','recent')
    a['km_group']=np.where(a.km.isna(),'absent','present')
    a['price_group']=np.select([a.relative_price< -np.log(1.2),a.relative_price>np.log(1.2)],['bas','haut'],default='central')
    for label,cols in {'seller_age_km':['seller_type','age_group','km_group'],
        'seller_price':['seller_type','price_group'],'km_price':['km_group','price_group'],
        'city_seller':['city','seller_type']}.items():
        a[label]=a[cols].astype(str).agg('|'.join,axis=1)
    groups=[]
    for col in ['seller_type','age_group','km_group','city','price_group','seller_age_km','seller_price','km_price','city_seller']:
        for key,g in a.groupby(col,observed=True):
            rates=g.groupby('fold').positive.mean()
            groups.append(dict(family=col,group=str(key),n=len(g),positive=int(g.positive.sum()),
                positive_rate=float(g.positive.mean()),positive_folds_above_half=int((rates>.5).sum()),
                positive_median=float(g.loc[g.positive,'discount'].median()) if g.positive.any() else None,
                s11_mae=float(abs(g.discount-g.s11).mean()),zero_mae=float(g.discount.mean())))
    gdf=pd.DataFrame(groups); gdf.to_csv(OUT/'groupes.csv',index=False)
    num=[]
    for col in ['reg_year','km','price_mad','relative_price','seller_n_ads','seller_since_months','n_photos','desc_length']:
        for pos,g in a.groupby('positive'):
            s=g[col]; num.append(dict(column=col,positive=bool(pos),n=len(g),missing=int(s.isna().sum()),
                q25=float(s.quantile(.25)),median=float(s.median()),q75=float(s.quantile(.75))))
    pd.DataFrame(num).to_csv(OUT/'numeriques.csv',index=False)
    loss=abs(a.discount-a.s11).to_numpy(); zero=a.discount.to_numpy(float); gain=loss-zero
    fold_gain=[float(gain[a.fold.to_numpy()==j].mean()) for j in range(1,6)]
    codes,labels=pd.factorize(a.seller_id); n=len(labels)
    sums=np.bincount(codes,weights=gain,minlength=n); counts=np.bincount(codes,minlength=n)
    rng=np.random.default_rng(660001); draws=[]
    for _ in range(100):
        ix=rng.integers(0,n,size=(50,n)); draws.extend(sums[ix].sum(1)/counts[ix].sum(1))
    strong=gdf[(gdf.n>=40)&(gdf.positive_rate>.5)&(gdf.positive_folds_above_half>=3)]
    gate=bool(gain.mean()>=.01 and sum(v>0 for v in fold_gain)>=4 or len(strong)>0)
    pos=a.loc[a.positive,'discount']
    result=dict(n_firm=len(a),n_positive=int(a.positive.sum()),n_zero=int((~a.positive).sum()),
        positive_rate=float(a.positive.mean()),positive_quantiles={str(q):float(pos.quantile(q)) for q in [0,.1,.25,.5,.75,.9,.95,1]},
        s11_firm_mae=float(loss.mean()),zero_firm_mae=float(zero.mean()),shared_firm_mae=float(abs(a.discount-a.shared).mean()),
        s11_contribution_global=float(loss.sum()/len(d)),s11_error_pct=float(loss.sum()/abs(d.discount-s11).sum()*100),
        zero_gain_firm=float(gain.mean()),zero_gain_by_fold=fold_gain,zero_gain_ci95=np.quantile(draws,[.025,.975]).tolist(),
        s11_shared_parity_max=parity,eligible_groups=strong.to_dict('records'),phase2_gate=gate,
        train_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),reserved_used=[])
    (OUT/'diagnostic.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf8')
    print(json.dumps(result,indent=2,ensure_ascii=False))

if __name__=='__main__': main()
