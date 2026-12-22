"""Audit and score P106. Historical exploratory comparison and separate
seller-disjoint raw comparison. NON-NESTED anchor diagnostic separate."""
import numpy as np,pandas as pd,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'deliverables/P106';SEEDS=[84471613,84471614]
d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
def masks(q):
    f=q.price_firm.eq(1).to_numpy();p=q.seller_type.eq('private').to_numpy();m=q.km.isna().to_numpy();old=(2019-q.reg_year>=12).to_numpy()
    return {'global':np.ones(len(q),bool),'firm':f,'dealer_known':~f&~p&~m,'private_known':~f&p&~m,'dealer_miss':~f&~p&m,'private_miss':~f&p&m,'old_known':old&~m,'dealer':~p,'missing':m}
def ci(x,g,seed=106):
    agg=pd.DataFrame({'idx':x.idx,'gain':np.asarray(g)}).groupby('idx').gain.mean()
    a=pd.DataFrame({'seller':d.iloc[agg.index].seller_id.to_numpy(),'g':agg.values}).groupby('seller').g.agg(['sum','size']).to_numpy();rng=np.random.default_rng(seed);R=[]
    for i in range(5000):
        z=rng.integers(len(a),size=len(a));R.append(a[z,0].sum()/a[z,1].sum())
    return np.quantile(R,[.025,.975]).tolist()
def hist():
    x=pd.concat([pd.read_csv(ROOT/f'p106_work/result_{s}_{f}.csv').assign(seed=s) for s in SEEDS for f in range(1,6)]).sort_values(['seed','idx']).reset_index(drop=True)
    base=pd.concat([pd.read_csv(ROOT/f'deliverables/P104/oof_P104_{s}.csv').assign(seed=s) for s in SEEDS]).sort_values(['seed','idx']).reset_index(drop=True)
    assert len(x)==10000 and np.array_equal(x[['idx','id','fold','seed']].values,base[['idx','id','fold','seed']].values)
    assert np.allclose(x.y,base.y) and np.allclose(x.I,base.P103_P104) and np.allclose(x['T'],base.P103T_P104)
    assert np.isfinite(x.select_dtypes('number')).all().all()
    m=masks(d.iloc[x.idx]);rows=[]
    for mode in ['I','T']:
        for c in x:
            if not c.startswith(mode+'_'):continue
            for seg,z in m.items():
                for w in [.1,.2,.3,.5,1.]:
                    p=x[mode]+w*z*(x[c]-x[mode]);g=abs(x.y-x[mode])-abs(x.y-p)
                    rows.append([mode,c,seg,w,int(z.sum()/2),float(abs(x.y-p).mean()),float(g.mean()),int((g.groupby([x.seed,x.fold]).mean()>0).sum()),*g.groupby(x.seed).mean().tolist()])
    r=pd.DataFrame(rows,columns=['base','expert','segment','weight','n_unique','mae','gain','wins','seed1','seed2']);r.to_csv(OUT/'P106_historical_results.csv',index=False)
    print('historical best',r.sort_values('gain',ascending=False).head(10).to_string(index=False))
    # Fixed P105 criterion: no candidate reaches even .001 MAE per mode.
    assert r.gain.max()<.001
    summary={'baseline_I':float(abs(x.y-x.I).mean()),'baseline_T':float(abs(x.y-x['T']).mean()),'n_candidates':len([c for c in x if c.startswith(('I_','T_'))]),'configurations':len(r),'selected':[]}
    for mode in ['I','T']:
        rr=r[r.base==mode].sort_values('gain',ascending=False).iloc[0]
        p=x[mode]+rr.weight*m[rr.segment]*(x[rr.expert]-x[mode]);g=abs(x.y-x[mode])-abs(x.y-p)
        summary[f'best_{mode}']={**rr.to_dict(),'bootstrap':ci(x,g)}
    return summary
def grouped():
    x=pd.concat([pd.read_csv(ROOT/f'p106_work/group_{f}.csv') for f in range(1,6)],ignore_index=True).sort_values('idx')
    assert len(x)==5000 and x.idx.is_unique and np.array_equal(x.id,d.id) and np.allclose(x.y,d.discount)
    folds=json.loads((OUT/'group_folds.json').read_text())
    for f in folds:
        it,iv=np.array(f['train_idx']),np.array(f['valid_idx']);assert not set(d.iloc[it].seller_id)&set(d.iloc[iv].seller_id)
        assert np.array_equal(np.sort(x.idx[x.fold==f['fold']]),np.sort(iv))
    assert np.isfinite(x.select_dtypes('number')).all().all()
    x.to_csv(OUT/'P106_grouped_oof.csv',index=False)
    rows=[]
    for c in x:
        if c in ['idx','id','y','fold']:continue
        err=abs(x.y-x[c]);base=abs(x.y-x.pool_control);g=base-err
        rows.append([c,float(err.mean()),float(g.mean()),int((g.groupby(x.fold).mean()>0).sum()),*ci(x,g)])
    r=pd.DataFrame(rows,columns=['model','mae','gain_vs_pool_control','wins','lo','hi']).sort_values('mae')
    r.to_csv(OUT/'P106_grouped_results.csv',index=False)
    print('grouped',r.to_string(index=False));return r.to_dict('records')
def diag():
    x=pd.concat([pd.read_csv(ROOT/f'p106_work/diagnostic_{s}.csv').assign(seed=s) for s in SEEDS],ignore_index=True).sort_values(['seed','idx']).reset_index(drop=True)
    assert len(x)==10000 and np.array_equal(x.id,d.iloc[x.idx].id) and np.allclose(x.y,d.iloc[x.idx].discount)
    assert np.isfinite(x.select_dtypes('number')).all().all()
    rows=[]
    for c in x:
        if c in ['idx','fold','id','y','T','seed']:continue
        for w in [.2,.5,1.]:
            p=x['T']+w*(x[c]-x['T']);g=abs(x.y-x['T'])-abs(x.y-p)
            rows.append([c,w,float(abs(x.y-p).mean()),float(g.mean()),int((g.groupby([x.seed,x.fold]).mean()>0).sum()),*g.groupby(x.seed).mean().tolist()])
    r=pd.DataFrame(rows,columns=['diagnostic','weight','apparent_mae','apparent_gain','wins','seed1','seed2']).sort_values('apparent_gain',ascending=False)
    r.to_csv(OUT/'P106_NON_NESTED_diagnostic.csv',index=False);print('NON-NESTED',r.head(10).to_string(index=False));return r.head(5).to_dict('records')
if __name__=='__main__':
    z={'historical':hist(),'grouped':grouped(),'non_nested_diagnostic':diag(),'decision':'retain P104; no P106 submission or candidate'}
    (OUT/'P106_summary.json').write_text(json.dumps(z,indent=2));print(json.dumps(z,indent=2))
