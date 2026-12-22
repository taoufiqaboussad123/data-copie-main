"""Compare every completed experiment on exactly aligned 10 external folds.
Fixed P101 shortlist evaluated jointly; no test outcome or public score used.
"""
import numpy as np,pandas as pd
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SEEDS=[84471613,84471614]
d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
def get_masks(q):
    f=q.price_firm.eq(1).to_numpy();p=q.seller_type.eq('private').to_numpy();m=q.km.isna().to_numpy();old=(2019-q.reg_year>=12).to_numpy()
    return {'global':np.ones(len(q),bool),'firm':f,'dealer_flex':~f&~p,'private_flex_known':~f&p&~m,'private_flex_missing':~f&p&m,
            'old_km_known':old&~m,'hard':old|m,'km_missing':m,'old_private_known':old&~m&p&~f,'old_dealer_known':old&~m&~p&~f}
def load(fam,stage):
    rows=[]
    for s in SEEDS:
        for f in range(1,6):
            path=ROOT/f'p{stage}_work/{fam}_{s}_{f}.csv'
            if not path.exists():return None
            a=pd.read_csv(path);r=pd.read_csv(ROOT/f'deliverables/P100/oof_{s}.csv').set_index('idx').loc[a.idx]
            assert len(a)==1000 and a.idx.is_unique and np.allclose(a.y,r.y) and np.allclose(a.P100,r.P100)
            a['seed']=s;rows.append(a)
    return pd.concat(rows,ignore_index=True).sort_values(['seed','idx']).reset_index(drop=True)
def score(x,pred):
    be=abs(x.y-x.P100);e=abs(x.y-pred);g=be-e
    wins=(g.groupby([x.seed,x.fold]).mean()>0).sum();seeds=g.groupby(x.seed).mean().to_numpy()
    return [e.mean(),g.mean(),int(wins),*seeds]
def boot(x,pred):
    g=pd.DataFrame({'idx':x.idx,'gain':abs(x.y-x.P100)-abs(x.y-pred)}).groupby('idx').gain.mean()
    v=pd.DataFrame({'seller':d.iloc[g.index].seller_id.to_numpy(),'gain':g.values}).groupby('seller').gain.agg(['sum','size'])
    rng=np.random.default_rng(102);s=[];vals=v[['sum','size']].to_numpy()
    for _ in range(5000):
        ii=rng.integers(len(v),size=len(v));s.append(vals[ii,0].sum()/vals[ii,1].sum())
    return np.quantile(s,[.025,.975])
def main():
    allr={};results=[]
    for stage,fam in [(101,f) for f in ['latent','mnar','jointfield','anchorcal','quantfield','pitfield','targetfield']]+[(102,f) for f in ['boundary','fingerprint','hierarchical','jointtree']]:
        x=load(fam,stage)
        if x is None:print('pending',fam);continue
        allr[fam]=x;mask=get_masks(d.iloc[x.idx])
        for c in x.columns:
            if c in ['seed','idx','fold','y','P100']:continue
            for seg,m in mask.items():
                for w in [.1,.2,.3,.5,1.]:
                    pred=x.P100+w*m*(x[c]-x.P100)
                    results.append([stage,fam,c,seg,w,int(m.sum()/2),*score(x,pred)])
    x=allr['jointfield'];m=get_masks(d.iloc[x.idx]);p=x.P100.copy();Y=x.y.to_numpy()
    # Pre-specified conservative combination from P101 results.
    rules=[('dealer_flex','jointfield','joint_gauss',.30),('old_km_known','latent','latent4',.20)]
    cand=[]
    for name,rr in [('P101_dealer_only',rules[:1]),('P101_dealer_and_old',rules),('P101_dealer_and_old_firm',rules+[('firm','pitfield','pit_dealer',.5)])]:
        z=p.copy()
        for seg,fam,c,w in rr:z+=w*m[seg]*(allr[fam][c]-p)
        z=np.maximum(0,z)
        row=[name,*score(x,z),*boot(x,z)]
        print(row,flush=True);cand.append(row)
        for seed in SEEDS:
            i=x.seed==seed
            pd.DataFrame({'idx':x.idx[i],'id':d.iloc[x.idx[i]].id.to_numpy(),'fold':x.fold[i],'y':x.y[i],'P100':p[i],'pred':z[i]}).to_csv(ROOT/f'p102_work/{name}_{seed}.csv',index=False)
    pd.DataFrame(cand,columns=['name','mae','gain','wins','seed1','seed2','ci_low','ci_high']).to_csv(ROOT/'deliverables/P102/P101_combined_results.csv',index=False)
    a=pd.DataFrame(results,columns=['stage','family','expert','segment','weight','n_unique','mae','gain','wins','seed1','seed2'])
    a.to_csv(ROOT/'deliverables/P102/P102_all_results.csv',index=False)
    for fam in ['boundary','fingerprint','hierarchical','jointtree']:
        print(fam,a[a.family==fam].sort_values('gain',ascending=False).head(15).to_string(index=False))
if __name__=='__main__':main()
