"""P104 comparative evaluation. Reused historical folds; no independent test.
Verify indices, fold, targets and baseline. No public leaderboard feedback.
"""
import numpy as np,pandas as pd
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'deliverables/P104'
SEEDS=[84471613,84471614]
d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
def masks(q):
    f=q.price_firm.eq(1).to_numpy();p=q.seller_type.eq('private').to_numpy();m=q.km.isna().to_numpy();old=(2019-q.reg_year>=12).to_numpy()
    return {'global':np.ones(len(q),bool),'missing':m,'firm':f,'private_miss':m&~f&p,'dealer':~f&~p,'private_known':~m&~f&p,'old_known':old&~m,'old_dealer_known':old&~m&~f&~p,'old_private_known':old&~m&~f&p,'dealer_miss':m&~f&~p,'hard':old|m}
def load():
    x=pd.concat([pd.read_csv(ROOT/f'deliverables/P103/oof_{s}.csv').assign(seed=s) for s in SEEDS]).sort_values(['seed','idx']).reset_index(drop=True)
    x=x.rename(columns={'INDUCTIVE':'P103','TRANSDUCTIVE':'P103T'})
    assert len(x)==10000 and np.array_equal(x.id,d.iloc[x.idx].id) and np.allclose(x.y,d.iloc[x.idx].discount)
    fams=['masked','net','factor','anchor','trim','tv','risk']
    for fam in fams:
        paths=[ROOT/f'p104_work/{fam}_{s}_{f}.csv' for s in SEEDS for f in range(1,6)]
        if not all(p.exists() for p in paths):
            print(fam,'incomplete',sum(p.exists() for p in paths),flush=True);continue
        a=pd.concat([pd.read_csv(p).assign(seed=s) for s in SEEDS for f in range(1,6) for p in [ROOT/f'p104_work/{fam}_{s}_{f}.csv']]).sort_values(['seed','idx']).reset_index(drop=True)
        assert np.array_equal(x[['seed','idx','fold']].values,a[['seed','idx','fold']].values)
        assert np.allclose(x[['y','P103','P103T']],a[['y','P103','P103T']],rtol=0,atol=1e-9)
        for c in a.columns.difference(['seed','idx','fold','y','P103','P103T','propensity']):x[fam+'::'+c]=a[c]
    a=pd.concat([pd.read_csv(ROOT/f'p103_work/forest_{s}_{f}.csv').assign(seed=s) for s in SEEDS for f in range(1,6)]).sort_values(['seed','idx']).reset_index(drop=True)
    assert np.array_equal(x[['seed','idx','fold']].values,a[['seed','idx','fold']].values) and np.allclose(a[['y','P100']],x[['y','P100']],rtol=0,atol=1e-9)
    x['P103_forest::relative_cdf5_risk_0.0']=a['relative_cdf5_risk_0.0']
    assert np.isfinite(x.select_dtypes('number')).all().all()
    return x
def metrics(x,p,base):
    e=np.abs(x.y-p);g=np.abs(x.y-x[base])-e;f=g.groupby([x.seed,x.fold]).mean();seed=g.groupby(x.seed).mean()
    return [float(e.mean()),float(g.mean()),int((f>0).sum()),*seed.tolist()]
def boot(x,p,base):
    g=pd.DataFrame({'idx':x.idx,'gain':np.abs(x.y-x[base])-np.abs(x.y-p)}).groupby('idx').gain.mean()
    a=pd.DataFrame({'seller':d.iloc[g.index].seller_id.to_numpy(),'g':g.values}).groupby('seller').g.agg(['sum','size']).to_numpy()
    rng=np.random.default_rng(104);sim=[]
    for i in range(5000):
        ix=rng.integers(len(a),size=len(a));sim.append(a[ix,0].sum()/a[ix,1].sum())
    return np.quantile(sim,[.025,.975]).tolist()
def main():
    x=load();m=masks(d.iloc[x.idx]);res=[]
    for c in [c for c in x if '::' in c]:
        fam,expert=c.split('::')
        for base in ['P103','P103T']:
            if fam=='anchor' and ((base=='P103T') != expert.startswith('aligned_T')):continue
            for seg,mask in m.items():
                for w in [.1,.2,.3,.5,1.]:
                    p=x[base]+w*mask*(x[c]-x[base])
                    res.append([base,fam,expert,seg,w,int(mask.sum()/2),*metrics(x,p,base)])
    a=pd.DataFrame(res,columns=['base','family','expert','segment','weight','n_unique','mae','gain','wins','seed1','seed2'])
    a.to_csv(OUT/'P104_all_results.csv',index=False)
    print(a.sort_values('gain',ascending=False).head(20).to_string(index=False))
    print('BEST BY FAMILY');print(a.loc[a.groupby(['base','family']).gain.idxmax()].sort_values(['base','gain'],ascending=[True,False]).to_string(index=False))
    print('GLOBAL');print(a[a.segment=='global'].loc[a[a.segment=='global'].groupby(['base','family']).gain.idxmax()].sort_values(['base','gain'],ascending=[True,False]).to_string(index=False))
    # This route is a fixed carry-over from P103, for the untouched segment.
    report={}
    for base in ['P103','P103T']:
        p=x[base]+m['private_miss']*(x['P103_forest::relative_cdf5_risk_0.0']-x[base]);x[base+'_guard']=p
        report[base]={'mae':metrics(x,p,base)[0],'gain':metrics(x,p,base)[1],'wins':metrics(x,p,base)[2],'seed_gains':metrics(x,p,base)[3:],'bootstrap_conditional_95':boot(x,p,base)}
    print('guard',report,flush=True)
    import json
    (OUT/'P104_guard_selection.json').write_text(json.dumps(report,indent=2))
    for s in SEEDS:
        x.loc[x.seed==s,['idx','id','fold','y','P100','P102_plus','P103','P103T','P103_guard','P103T_guard']].to_csv(OUT/f'oof_guard_{s}.csv',index=False)
if __name__=='__main__':main()
