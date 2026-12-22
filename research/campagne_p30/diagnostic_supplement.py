"""Post-evaluation descriptive check; no model selection or fitting."""
from diagnostic import *

def main():
    d=pd.read_csv(ROOT/'data/train.csv',usecols=['discount','price_mad','price_firm','km','make','model','reg_year'])
    it,_=next(KFold(5,shuffle=True,random_state=220319).split(d))
    d=d.iloc[it].loc[lambda x:x.price_firm.eq(0)].copy()
    d['k']=classes(d.discount); d['u']=np.log(price(d.price_mad.to_numpy())); d['missing']=d.km.isna()
    cohort=pd.cut(d.reg_year,[0,2005,2011,2015,2020,np.inf]).astype(str)
    d['stratum']=d.make.astype(str)+'|'+d.model.astype(str)+'|'+cohort
    n=d.groupby(['stratum','missing']).u.transform('size'); s=d[n>=5].copy()
    s['du']=s.u-s.groupby(['stratum','missing']).u.transform('mean')
    s['dk']=s.k-s.groupby(['stratum','missing']).k.transform('mean')
    result=dict(note='Descriptif ajouté après évaluation, sans ajustement du modèle.',
        raw_pearson_all=float(d[['k','u']].corr().iloc[0,1]),
        raw_pearson_same_subset=float(s[['k','u']].corr().iloc[0,1]),
        within_pearson=float(s[['dk','du']].corr().iloc[0,1]),subset_rows=len(s))
    (OUT/'diagnostic_supplement.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
if __name__=='__main__': main()
