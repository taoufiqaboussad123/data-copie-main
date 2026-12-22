from .validation import T, D, DATA, protocols, partitions, normalized, pd, np, hashlib, ROOT
import re, platform, sklearn, lightgbm, json
test=pd.read_csv(DATA/'test.csv')
rows=[]
for name,t in [('train',T),('test',test)]:
    a=normalized(t,'deux')
    cc=t.engine_l.gt(10)
    low=t.price_mad.lt(1000)
    assert not (cc & t.seller_type.ne('dealer')).any()
    assert not (low & t.seller_type.ne('private')).any()
    assert (a.price_mad%500==0).all()
    # Les voisins de comparaison sont exclusivement issus du train sans les formats atypiques.
    normal=T[T.price_mad.ge(1000)]
    by=normal.groupby(['make','model','reg_year']).price_mad.agg(['median','size'])
    matched=t.loc[low].join(by,on=['make','model','reg_year']).query('size >= 2')
    delta=np.abs(np.log(matched.price_mad/matched['median']))
    corrected=np.abs(np.log(1000*matched.price_mad/matched['median']))
    matches=[]
    for idx,ver in t.loc[cc,'version'].dropna().items():
        tokens=[float(x) for x in re.findall(r'(?<!\d)([0-6]\.\d{1,2})(?!\d)',str(ver))]
        if tokens: matches.append(any(abs(x-a.engine_l[idx])<.051 for x in tokens))
    rows.append(dict(table=name,prix_bas=int(low.sum()),cc=int(cc.sum()),cc_vendeurs=t.loc[cc,'seller_id'].nunique(),
        cc_mixte=int((cc.groupby(t.seller_id).nunique()>1).sum()),texte_exploitable=len(matches),accord=int(sum(matches)),
        prix_comparables=len(matched),ameliores=int((delta>corrected).sum()),err_log_avant=delta.median(),
        err_log_apres=corrected.median(),prix_min_normal=t.loc[~low,'price_mad'].min(),prix_max_bas=t.loc[low,'price_mad'].max()))
pd.DataFrame(rows).to_csv(D/'unites.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False))
rows=[]
for p in list(protocols)+['test']:
    frame=T if p!='test' else test
    splits=partitions(p) if p!='test' else [(np.arange(len(T)),np.arange(len(test)))]
    assert np.array_equal(np.sort(np.concatenate([v for i,v in splits])),np.arange(len(frame)))
    for j,(i,v) in enumerate(splits,1):
        assert set(T.iloc[i].id).isdisjoint(frame.iloc[v].id)
        val=frame.iloc[v]
        known=val.seller_id.isin(T.iloc[i].seller_id)
        pro=val.seller_type.eq('dealer')
        rows.append(dict(protocole=p,pli=j,n=len(v),pro=int(pro.sum()),pro_connus=int((pro&known).sum()),
                         particuliers_connus=int((~pro&known).sum()),fermes=int(val.price_firm.sum()),km_abs=int(val.km.isna().sum())))
data=pd.DataFrame(rows)
data.to_csv(D/'partitions.csv',index=False)
print(data.groupby('protocole').sum())
meta={'runtime':[platform.python_version(),sklearn.__version__,lightgbm.__version__,pd.__version__,np.__version__],
      'sha256':{str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in
          [*DATA.glob('*.csv'),*(ROOT/'kit').glob('*.py'),*D.glob('*.py')]}}
(D/'versions.json').write_text(json.dumps(meta,indent=2))
