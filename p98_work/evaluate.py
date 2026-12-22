import numpy as np,pandas as pd
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def load():
    d=pd.read_csv(ROOT/'artifacts/data/train.csv');rows=[]
    for s in [84471613,84471614]:
        for f in range(1,6):
            a=pd.read_csv(ROOT/f'p98_work/cal_{s}_{f}.csv')
            for fam in ['mixture','residual','geocal']:
                path=ROOT/f'p98_work/{fam}_{s}_{f}.csv'
                if path.exists():
                    b=pd.read_csv(path)
                    assert np.array_equal(a.idx,b.idx) and np.allclose(a.P97,b.P97)
                    a=pd.concat([a,b.drop(columns=['idx','fold','y','P97'])],axis=1)
            q=d.iloc[a.idx]
            a['seed']=s;a['seller_id']=q.seller_id.to_numpy();a['id']=q.id.to_numpy()
            a['firm']=q.price_firm.to_numpy()==1;a['private']=q.seller_type.eq('private').to_numpy();a['missing']=q.km.isna().to_numpy();a['age']=2019-q.reg_year.to_numpy()
            rows.append(a)
    return pd.concat(rows,ignore_index=True)
def evaluate(x):
    p=x.P97.to_numpy();y=x.y.to_numpy();base=abs(p-y)
    firm=x.firm.to_numpy();priv=x.private.to_numpy();miss=x.missing.to_numpy();flex=~firm
    masks={'global':np.ones(len(x),bool),'firm':firm,'private_flex':priv&flex,'dealer_flex':~priv&flex,'private_flex_missing':priv&flex&miss,'private_flex_known':priv&flex&~miss,'missing':miss}
    r=[]
    for col in x.columns:
        if col in ['idx','fold','y','P97','seed','seller_id','id','firm','private','missing','age']:continue
        if x[col].isna().any():continue
        q=x[col].to_numpy()
        for m,mask in masks.items():
            for w in [.15,.25,.4,.6,1.]:
                v=np.where(mask,(1-w)*p+w*q,p)
                g=base-abs(v-y);s=pd.Series(g).groupby([x.seed,x.fold]).mean()
                r.append([col,m,w,abs(v-y).mean(),g.mean(),g[mask].mean(),int((s>0).sum()),g[x.seed==84471613].mean(),g[x.seed==84471614].mean()])
    return pd.DataFrame(r,columns=['expert','segment','weight','mae','gain','segment_gain','wins','gain_seed1','gain_seed2'])
if __name__=='__main__':
    x=load();r=evaluate(x)
    r.to_csv(ROOT/'p98_work/route_search.csv',index=False)
    for s,g in r.groupby('segment'):
        print(s,'BEST POSITIVE BOTH SEEDS',g[(g.gain_seed1>0)&(g.gain_seed2>0)].nlargest(6,'gain').to_string(index=False))
