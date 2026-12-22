"""Audit descriptif NHXDS. Aucun ajustement, aucune génération de plis."""
from pathlib import Path
import hashlib, json, zipfile
import numpy as np
import pandas as pd

out=Path(__file__).resolve().parent
r=out.parent
root=r.parent
d=r/'transmission_astra_20261215'
def load(path):
    return json.loads(path.read_text(encoding='utf8'))
def sha(data):
    return hashlib.sha256(data).hexdigest()
def save(df,name):
    df.to_csv(out/(name+'.csv'),index=False,float_format='%.8f')

m=load(d/'manifest_archive.json')
checks={}
with zipfile.ZipFile(d/'archive_scientifique.zip') as z:
    assert set(z.namelist())==set(m['files'])|{'research/transmission_astra_20261215/manifest_archive.json'}
    assert json.loads(z.read('research/transmission_astra_20261215/manifest_archive.json'))==m
    for name,meta in m['files'].items():
        assert not any(k in name for k in ('8173','9029','..'))
        data=z.read(name)
        assert sha(data)==meta['sha256'] and len(data)==meta['bytes']
    checks['zip_verified']=len(m['files'])
    checks['zip_diff_local']=[name for name,meta in m['files'].items() if not (root/name).is_file() or sha((root/name).read_bytes())!=meta['sha256']]
for name,expected in m['official_data_sha256'].items():
    assert sha((root/name).read_bytes())==expected
manifest=load(r/'submission9/manifest.json')
for name,digest in manifest['sha256'].items():
    assert sha((root/name).read_bytes())==digest
checks['s9_hashes']=len(manifest['sha256'])
with np.load(r/'submission9/predictions.npz',allow_pickle=False) as w:
    final=.5*w['s8']+.25*w['p22_shared']+.25*w['p25bis']
    checks['max_abs_bis_s8']=float(abs(w['p25bis']-w['s8']).max())
    checks['max_abs_fixed_submission']=float(abs(final-(.75*w['s8']+.25*w['p22_shared'])).max())
    sent=pd.read_csv(root/'submissions/submission9_blend_p26.csv',usecols=['discount'],dtype=str).astype(float)
    assert np.array_equal(sent.discount,final)
    checks['submitted_predictions_verified']=len(final)
def read(split):
    return pd.read_csv(root/'data'/f'{split}.csv',usecols=lambda k:k not in ('id','seller_id','n_messages'))
t=read('train')
test=read('test')
n=len(t)
assert n==5000 and len(test)==3000
with np.load(r/'campagne_p26/oof_aligned.npz') as o:
    assert np.array_equal(o['idx'],np.arange(n))
    t['fold']=o['fold']
    t['s8']=o['s8']
    t['proc']=o['s8_p22_p25bis']
for j in range(1,6):
    mask=t.fold.eq(j)
    for name,attrs in [('p22/fold',{'s8':'s8','shared':'p22','p0_shared':'p0','pm_shared':'pm'}),
                       ('p25bis/final_fold',{'s8':'s8','selected':'bis'})]:
        with np.load(r/f'campagne_{name}_{j}.npz') as z:
            assert np.array_equal(z['idx'],np.flatnonzero(mask)) and mask.sum()==1000
            for key,col in attrs.items():
                if col=='s8': assert np.array_equal(t.loc[mask,col],z[key])
                else: t.loc[mask,col]=z[key]
assert np.allclose(t.proc,.5*t.s8+.25*t.p22+.25*t.bis,atol=1e-12,rtol=0)
t['fixed']=.75*t.s8+.25*t.p22
y=t.discount
t['e']=y-t.fixed
t['loss']=abs(t.e)
t['u']=t.e>0
t['v']=t.e<0
t['z']=y==0
t['atom']=y==.3
t['low']=y<=.3
t['large']=y>=15
t['pL']=t.p0+(1-t.p0)*t.pm
t['C0']=t.z-t.p0
t['CL']=t.low-t.pL
t['gain']=abs(y-t.s8)-t.loss
t['proc_gain']=abs(y-t.s8)-abs(y-t.proc)
t['direction']=np.sign(t.e)
t['old']=t.reg_year<=2011
t['missing']=t.km.isna()
t['kind']=t.seller_type+'_'+t.price_firm.astype(str)
for df in (t,test):
    df['price']=df.price_mad.where(df.price_mad>=1000,df.price_mad*1000)
    df['motor']=df.engine_l.where(df.engine_l<=10,df.engine_l/1000)
    df['opts']=df.filter(regex='^opt_').sum(axis=1)
    df['photos']=pd.cut(df.n_photos,[-1,2,5,10],labels=['0-2','3-5','6-10'])
def bounds(h,cols):
    lo=h[cols].min(axis=1); hi=h[cols].max(axis=1)
    return np.maximum(lo-h.discount,0)+np.maximum(h.discount-hi,0)
t['oracle']=bounds(t,['s8','p22'])
t['same']=((y-t.s8)*(y-t.p22))>0
t['both5']=t.same&(np.minimum(abs(y-t.s8),abs(y-t.p22))>=5)
t['both10']=t.same&(np.minimum(abs(y-t.s8),abs(y-t.p22))>=10)
t['opposite']=((y-t.s8)*(y-t.p22))<0
t['gap']=abs(t.s8-t.p22)
t['regime']=np.select([t.p0>=.5,t.pL>=.5],['zero','min'],'tail')
t['target_band']=pd.cut(y,[-1,0,.3,5,10,14.9999,100],labels=['0','0.3','0.4-5','5.1-10','10.1-14.9','15+'])
t['pred_band']=pd.cut(t.fixed,[-1,.3,2,5,10,15,100])
t['age_band']=pd.cut(t.reg_year,[0,2005,2011,2015,2020])
t['positive']=y.where(y>.3)
t['tau']=(.5-t.pL)/(1-t.pL)
t['quantile_bin']=pd.cut(t.tau,[-1e10,0,.05,.2,.35,.5])
def stats(h):
    e=h.e; L=h.loss
    return dict(n=len(h),mae=L.mean(),contribution=L.sum()/n,signed=e.mean(),med_e=e.median(),under=h.u.mean(),over=h.v.mean(),p90=L.quantile(.9),
        y_med=h.discount.median(),pred_med=h.fixed.median(),s8=abs(h.discount-h.s8).mean(),p22=abs(h.discount-h.p22).mean(),proc=abs(h.discount-h.proc).mean(),
        gain=h.gain.mean(),proc_gain=h.proc_gain.mean(),same=h.same.mean(),opposite=h.opposite.mean(),both5=h.both5.sum(),oracle=h.oracle.mean(),
        zero=h.z.mean(),p0=h.p0.mean(),low=h.low.mean(),pL=h.pL.mean(),large=h.large.mean(),positive_median=h.positive.median())
def groups(h,keys):
    return pd.DataFrame([{**dict(zip(keys,k)),**stats(g)} for k,g in h.groupby(keys,observed=True,dropna=False)])
f=t[t.price_firm==0].copy()
old=f[f.old&f.missing]
rows=[]
for k,h in [('all',t),('flex',f),('firm',t[t.price_firm==1]),('old_missing',old),('old_missing_private',old[old.seller_type=='private']),('old_missing_dealer',old[old.seller_type=='dealer']),('same',t[t.same]),('both5',t[t.both5]),('both10',t[t.both10]),('opposite',t[t.opposite]),('same_s8_p22',t[t.gap<1]),('both10_flex',f[f.both10])]:
    rows.append(dict(segment=k,**stats(h)))
save(pd.DataFrame(rows),'totaux')
for name,h,keys in [('plis',t,['fold']),('populations',t,['kind','missing']),('statut',t,['kind']),('cohortes',f,['age_band','missing']),('cible',t,['target_band']),('photos',t,['kind','photos']),('prediction',f,['seller_type','pred_band']),('regime',t,['kind','regime']),('anciens',old,['seller_type','photos'])]:
    save(groups(h,keys),name)
checks['corr']={}
for label,h in [('all',t),('flex',f),('old_missing',old)]:
    checks['corr'][label]={}
    for b in ['p22','bis']:
        a=h.discount-h.s8; c=h.discount-h[b]
        checks['corr'][label][b]=[a.corr(c),abs(a).corr(abs(c))]
checks['oracle_3']=bounds(t,['s8','p22','bis']).mean()
checks['oracle_choice']=np.minimum(abs(y-t.s8),abs(y-t.p22)).mean()
checks['without_one_fold']=[t.loc[t.fold.ne(j),'gain'].mean() for j in range(1,6)]
checks['firm_nonzero']=[int((t.loc[t.price_firm.eq(1),'fixed']>0).sum()),int((final[test.price_firm.eq(1)]>0).sum())]
checks['version']=[t.version.notna().sum().item(),t.version.nunique(),int(t.version.value_counts().max())]
checks['targets']=[int((y==0).sum()),int((y==.3).sum()),int(((y>0)&(y<.3)).sum())]
checks['cohort_counts']=[]
for h in [t,test]:
    checks['cohort_counts'].append([len(h),int(h.price_firm.sum()),int(h.seller_type.eq('dealer').sum()),int(h.km.isna().sum()),int((h.price_firm.eq(0)&h.km.isna()&h.reg_year.le(2011)).sum()),h.motor.corr(h.fiscal_power,method='spearman'),int((h.price_mad<1000).sum()),int((h.engine_l>10).sum())])
# Calibration observée aux seules probabilités archivées
cal=[]
for name,h in [('all',t),('flex',f),('old_missing',old),*list(t.groupby('kind'))]:
    for label,prob,response,g in [('zero','p0','z',h),('minimal_if_positive','pm','atom',h[~h.z]),('low','pL','low',h)]:
        for band,w in [('all',g),*list(g.groupby(pd.cut(g[prob],[0,.1,.25,.4,.5,.6,.75,.9,1],include_lowest=True),observed=True))]:
            cal.append(dict(segment=name,event=label,bin=str(band),n=len(w),forecast=w[prob].mean(),observed=w[response].mean(),brier=((w[response]-w[prob])**2).mean()))
save(pd.DataFrame(cal),'calibration')
tail=t[t.regime.eq('tail')].copy()
tail['error_low']=tail.low.astype(float)-tail.pL
tail['error_tail']=(~tail.low)*((tail.discount<=tail.p22).astype(float)-tail.tau)
tail['error_total']=(tail.discount<=tail.p22).astype(float)-.5
tail['gate']=(1-tail.tau)*tail.error_low
assert np.allclose(tail.gate+tail.error_tail,tail.error_total)
def calib(name,h):
    w=h[~h.low]
    return dict(group=str(name),n=len(h),n_tail=len(w),forecast_low=h.pL.mean(),observed_low=h.low.mean(),rank=w.tau.mean(),
                coverage=(w.discount<=w.p22).mean(),gate=h.gate.mean(),severity=h.error_tail.mean(),total=h.error_total.mean(),exact=(h.discount==h.p22).mean(),gain=h.gain.mean())
parts=[calib('all',tail)]
for c in ['kind','quantile_bin','fold','age_band','missing','photos']:
    parts.extend(calib(c+' '+str(k),w) for k,w in tail.groupby(c,observed=True))
parts.append(calib('old_missing_flex',tail[tail.missing&tail.old&tail.price_firm.eq(0)]))
save(pd.DataFrame(parts),'queue')

# Analyses descriptives des données brutes et des gradients de MAE
f['prob_band']=pd.cut(f.pL,[0,.1,.25,.5,.75,1],include_lowest=True)
f['km_band']=pd.cut(f.km,[-1,0,50000,100000,150000,200000,400000])
f['score_band']=pd.cut(f.fixed,[-1,2,5,9,13,100])
f['disagreement']=pd.cut(f.gap,[-1,.5,1,2,4,100])
f['state']=f.service_history.fillna('absent')
for name,keys in [('gradient',['prob_band']),('gradient_plis',['prob_band','fold']),('gradient_prix',['seller_type','score_band','prob_band']),('service',['seller_type','state','missing']),('commerce',['state','photos']),('distance',['disagreement']),('km',['km_band','old'])]:
    save(groups(f,keys),name)
h=f[~f.z].copy()
h['near']=h.discount.between(.4,1.5)
cities=h.groupby('city').agg(n=('atom','size'),atom=('atom','mean'),pm=('pm','mean'),y=('discount','median'),y_above_atom=('positive','median'),large=('large','mean'))
save(cities.reset_index(),'villes')
save(h.groupby('age_band',observed=True).agg(n=('z','size'),atom=('atom','sum'),presque=('near','sum'),large=('large','mean'),median=('discount','median')).reset_index(),'plancher')
save(t.groupby('reg_year').agg(n=('z','size'),missing=('missing','mean'),price=('price','median'),km=('km','median'),med=('discount','median'),tail=('large','mean'),mae=('loss','mean')).reset_index(),'annees')
save(f[['reg_year','price','km','motor','fiscal_power','seller_n_ads','desc_length','n_photos','opts','first_owner','missing','ad_hour']].corr('spearman').reset_index(),'rangs')
# Bornes calculées sur les résultats observés, sans ajuster de modèle
gaps=t.fixed.between(0,.3,inclusive='neither')
checks['gap_n']=int(gaps.sum())
checks['oracle_gap_gain']=np.where(gaps,np.where(y==0,t.fixed,.3-t.fixed),0).sum()/n
checks['max_nearest_gain']=np.where(gaps,np.minimum(t.fixed,.3-t.fixed),0).sum()/n
checks['gain_components']=[t.loc[flag,'gain'].sum()/n for flag in (t.opposite,t.same,~t.same&~t.opposite)]
checks['city_rank_corr']=[cities.atom.corr(cities[key],method='spearman') for key in ['y_above_atom','large','pm']]
checks['firm_gain_sums']=t[t.price_firm.eq(1)].groupby('fold').gain.sum().tolist()
checks['sign_by_fold']=f.groupby(['prob_band','fold'],observed=True).direction.mean().unstack().values.tolist()
checks['tail_by_fold']=[]
for _,g in tail.groupby('quantile_bin',observed=True):
    w=g[~g.low]
    checks['tail_by_fold'].append(((w.discount<=w.p22)-w.tau).groupby(w.fold).mean().tolist())
checks['null_count']=read('train').isna().sum().to_dict()
checks['old_raw']={}
for key,w in [('train',t),('test',test)]:
    a=w[(w.reg_year<=2011)&w.price_firm.eq(0)]
    checks['old_raw'][key]=[len(a),int(a.km.isna().sum()),int(a.km.gt(200000).sum())]

# Paires exhaustives. Les lignes se répètent, pas de test i.i.d.
def match(w,cols):
    h=w[w.price_firm.eq(0)&w.reg_year.le(2011)].copy()
    h['ln']=np.log(h.price)
    a=h[h.km.isna()]
    b=h[h.km.notna()]
    pairs=a.reset_index().merge(b.reset_index(),on=cols,suffixes=('_m','_o'))
    pairs['diff']=pairs.ln_m-pairs.ln_o
    return pairs
qrows=[]
for source,w in [('train',t),('test',test)]:
    for c in [['make','model','reg_year'],['make','model','reg_year','seller_type']]:
        q=match(w,c)
        for key,x in [('all',q),('same_price',q[abs(q['diff'])<=.15]),('less',q[q['diff']<-.15]),('more',q[q['diff']>.15])]:
            row=dict(source=source,keys='+'.join(c),stratum=key,n=len(x),absent=x.index_m.nunique(),known=x.index_o.nunique(),price_ratio=np.exp(x['diff'].median()))
            if source=='train':
                for field in ['discount','large','low','loss','direction','e','fixed','pL']:
                    for tag in ['m','o']:
                        row[field+'_'+tag]=x[field+'_'+tag].mean()
            qrows.append(row)
save(pd.DataFrame(qrows),'paires')

# Bornes analytiques a posteriori, sans produire de prédictions par annonce.
# min_c sum |e-c| = somme moitié haute - somme moitié basse.
def optimistic(w,keys):
    parts=[]
    for k,v in w.groupby(keys,observed=True,dropna=False):
        e=np.sort(v.e.to_numpy())
        j=len(e)//2
        best=e[len(e)-j:].sum()-e[:j].sum()
        parts.append((len(e),abs(e).sum()-best))
    return dict(groups='+'.join(keys),cells=len(parts),minimum=min(p[0] for p in parts),bound_gain=sum(p[1] for p in parts)/n)
bounds_rows=[optimistic(f,keys) for keys in [['seller_type'],['state'],['photos'],['city'],['age_band','missing'],['prob_band'],['score_band'],['prob_band','score_band'],['prob_band','seller_type'],['prob_band','seller_type','score_band']]]
save(pd.DataFrame(bounds_rows),'bornes')
t['gt5']=t.discount>5
t['above']=t.discount>t.p22
t['cal_group']=pd.cut(t.pL,[0,.1,.25,.5,.75,1],include_lowest=True)
t['service']=t.service_history.fillna('absent')
c=t[t.price_firm.eq(0)].copy()
c['pbin']=pd.cut(c.fixed,[-1,2,5,9,13,100])
c['pricebin']=pd.qcut(c.price,5,labels=False)
c['known']=~c.missing
summary=[]
# Comparer deux groupes en donnant aux strates communes un poids égal
# au plus petit des deux effectifs dans la strate.
def compare(label,h,groups,flag,fields):
    w=h.assign(g=flag.loc[h.index].astype(int))
    agg=w.groupby(groups+['g'],observed=True)[fields].mean().unstack('g')
    sizes=w.groupby(groups+['g'],observed=True).size().unstack('g').dropna()
    means=agg.loc[sizes.index]
    for col in fields:
        u=means[col].dropna()
        freq=sizes.loc[u.index]
        weights=freq.min(axis=1)
        x,y=np.average(u[[0,1]],axis=0,weights=weights)
        summary.append(dict(comparison=label,field=col,cells=len(u),n0=int(freq[0].sum()),n1=int(freq[1].sum()),matched=int(weights.sum()),zero=x,one=y,diff=y-x))
compare('absent_vs_connu',c,['reg_year','seller_type','pricebin'],c.missing,['large','low','loss','direction','discount','fixed'])
compare('non_vs_oui',c[c.service.ne('absent')],['seller_type','age_band','missing','photos','cal_group'],c.service.eq('non'),['large','low','loss','direction','e'])
compare('L_025_05_vs_01',c[(c.pL<=.1)|((c.pL>.25)&(c.pL<=.5))],['pbin','seller_type','missing','age_band'],c.pL>.25,['direction','u','v','loss','e'])
compare('ville_M_vs_C',c[c.city.isin(['Marrakech','Casablanca'])],['age_band','seller_type','missing','photos','service','pricebin'],c.city.eq('Marrakech'),['large','low','loss','direction','discount','fixed','z','atom'])
save(pd.DataFrame(summary),'contrastes')
checks['counts_by_target']=[int((t.discount>=15).sum()),int(f.large.sum())]
save(groups(f,['seller_type','price_firm']),'distribution')
checks['P22_share_of_wins']=t.groupby('fold').gain.sum().nlargest(2).sum()/t.gain.sum()
checks['low_positive_component']=[int((w.fixed.between(0,.3,inclusive='neither')).sum()) for w in [t,f]]
checks['total_positive']=int((y>.3).sum())
checks['observed_gain']=t.gain.mean()
checks['all_ooF_verified']=True

# Tests de cohérence, archives et sensibilité aux choix d'agrégation.
assert abs(t.proc.sub(y).abs().mean()-3.09403)<.000005
assert np.allclose(t.p22.eq(0),t.p0.ge(.5))
assert np.allclose(t.p22.le(.3),t.pL.ge(.5))
assert np.allclose(t.fixed[t.price_firm.eq(1)],t.p22[t.price_firm.eq(1)]*.25)
assert np.allclose(t.loss.sum()/n,sum(groups(t,['kind','missing']).contribution))
assert abs(t.gain.mean()-sum(checks['gain_components']))<1e-12
checks['n_concordance']=[int(i.sum()) for i in [t.same,t.opposite,~t.same&~t.opposite]]
checks['active_firm']=stats(t[t.price_firm.eq(1)&(t.fixed>0)])
checks['active_firm']['both5']=int(checks['active_firm']['both5'])
checks['active_firm']['positive_n']=int(((t.price_firm==1)&(t.fixed>0)&(y>0)).sum())
checks['full_fit_inner_mae']=manifest['p25bis_inner_mae']
checks['branch_equality']=[int((t.bis[t.fold==j]==t.s8[t.fold==j]).sum()) for j in range(1,6)]
checks['near_gap_mae']=t.loc[gaps,'loss'].sum()/n
checks['quarter_gain']=t.groupby('cal_group',observed=True).gain.sum().div(n).tolist()
checks['flex_quarter_gain']=f.groupby('prob_band',observed=True).gain.sum().div(n).tolist()
checks['oracle_band_gain']=float((t.loss-t.oracle).mean())
checks['total_70']=float((t.loss.mean()-2.70)/(t.loss-t.oracle).mean())
checks['loss_oracle_old']=float((old.loss-old.oracle).sum()/n)
checks['high_km']=int(f.km.gt(200000).sum())
checks['version_count']=int(t.version.notna().sum())
checks['target_grids']=[bool(np.allclose(y*10,np.rint(y*10))),bool((t.price%500==0).all()),bool((t.km.dropna()%500==0).all())]
checks['zero_prediction_count']=int(t.fixed.eq(0).sum())
checks['versions']={'numpy':np.__version__,'pandas':pd.__version__}
(out/'controles.json').write_text(json.dumps(checks,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
# Rendu vectoriel local, une barre exprime des points de pourcentage.
def chart(name,title,subtitle,labels,values,limits,unit,color):
    a,b=limits
    def px(x):return 235+(x-a)*540/(b-a)
    height=142+len(values)*46
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="900" height="{height}" viewBox="0 0 900 {height}" role="img"><title>{title}</title>',
         '<rect width="100%" height="100%" rx="15" fill="#f3f6fa"/>',
         '<g font-family="Segoe UI,Arial,sans-serif" fill="#102843">',
         f'<text x="26" y="36" font-size="22" font-weight="bold">{title}</text>',
         f'<text x="26" y="64" font-size="15">{subtitle}</text>']
    for tick in np.linspace(a,b,5):
        svg.append(f'<path d="M{px(tick)} 85 V{height-40}" stroke="#ccd5df"/><text x="{px(tick)}" y="{height-17}" font-size="13" text-anchor="middle">{tick:.2f}</text>')
    svg.append(f'<path d="M{px(0)} 85 V{height-40}" stroke="#102843" stroke-width="1.5"/>')
    for i,(label,val) in enumerate(zip(labels,values)):
        top=92+46*i
        fill=color if val>=0 else '#bb4c2b'
        value=f'{val:.2f}'.replace('.',',')
        svg.append(f'<text x="26" y="{top+19}" font-size="15">{label}</text><rect x="{min(px(val),px(0))}" y="{top}" width="{abs(px(val)-px(0))}" height="26" rx="3" fill="{fill}"/><text x="875" y="{top+19}" font-size="15" text-anchor="end" font-weight="bold">{value} {unit}</text>')
    import re
    graphic=re.sub(r'>(-?\d+)\.(\d{2})</text>',r'>\1,\2</text>',''.join(svg)+'</g></svg>')
    (out/(name+'.svg')).write_text(graphic,encoding='utf8')
chart('gradient','Quand S9 fixe surestime-t-il la remise ?','Résidu médian par probabilité P22 de remise ≤ 0,3 %. Une valeur positive indique une sous-estimation.',
      ['0 à 10 % · 843','10 à 25 % · 1 043','25 à 50 % · 912','50 à 75 % · 595','75 à 100 % · 401'],
      f.groupby('prob_band',observed=True).e.median(),(-1,1),'pt','#007e78')
chart('pertes','Où se concentrent les pertes ?','Contribution à la MAE globale des 5 000 annonces. Les quatre groupes sont disjoints.',
      ['Pros · négociables','Pros · fermes','Particuliers · négociables','Particuliers · fermes'],
      t.groupby('kind').loss.sum()/n,(0,2),'pt','#23658c')
chart('couverture','P22 · les quantiles intermédiaires sont trop hauts','Écart de couverture en points, parmi les remises supérieures à 0,3 %. À gauche, rang demandé et effectif.',
      ['0 à 5 % · 40','5 à 20 % · 201','20 à 35 % · 408','35 à 50 % · 1 610'],
      [100*(x['coverage']-x['rank']) for x in parts if x['group'].startswith('quantile_bin')],(-5,15),'pts','#007e78')
