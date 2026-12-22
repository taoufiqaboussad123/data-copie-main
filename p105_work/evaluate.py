"""P105 comparative analysis. Reused historical folds; exploratory selection only."""
import numpy as np,pandas as pd,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'deliverables/P105';SEEDS=[84471613,84471614]
d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
def load():
    x=pd.concat([pd.read_csv(ROOT/f'deliverables/P104/oof_P104_{s}.csv').assign(seed=s) for s in SEEDS]).sort_values(['seed','idx']).reset_index(drop=True)
    x=x.rename(columns={'P103_P104':'I','P103T_P104':'T'})
    assert len(x)==10000 and x.groupby('seed').idx.nunique().eq(5000).all() and np.array_equal(x.id,d.iloc[x.idx].id) and np.allclose(x.y,d.iloc[x.idx].discount)
    for fam in ['result','kernel','trans']:
        a=pd.concat([pd.read_csv(ROOT/f'p105_work/{fam}_{s}_{f}.csv').assign(seed=s) for s in SEEDS for f in range(1,6)]).sort_values(['seed','idx']).reset_index(drop=True)
        assert np.array_equal(x[['seed','idx','fold','id']].values,a[['seed','idx','fold','id']].values) and np.allclose(x[['y','I','T']],a[['y','I','T']],rtol=0,atol=1e-9)
        for c in a.columns.difference(['seed','idx','fold','id','y','I','T']):x[c]=a[c]
    assert np.isfinite(x.select_dtypes('number')).all().all()
    return x
def masks(q):
    f=q.price_firm.eq(1).to_numpy();p=q.seller_type.eq('private').to_numpy();m=q.km.isna().to_numpy();old=(2019-q.reg_year>=12).to_numpy()
    return {'global':np.ones(len(q),bool),'firm':f,'dealer_known':~f&~p&~m,'private_known':~f&p&~m,'dealer_miss':~f&~p&m,'private_miss':~f&p&m,'old_known':old&~m,'missing':m,
        'old_dealer_known':old&~f&~p&~m,'old_private_known':old&~f&p&~m}
def metrics(x,p,base):
    err=abs(x.y-p);g=abs(x.y-x[base])-err;fold=g.groupby([x.seed,x.fold]).mean();seed=g.groupby(x.seed).mean()
    return [float(err.mean()),float(g.mean()),int((fold>0).sum()),*seed.tolist()]
def boot(x,p,base):
    g=pd.DataFrame({'idx':x.idx,'gain':abs(x.y-x[base])-abs(x.y-p)}).groupby('idx').gain.mean()
    a=pd.DataFrame({'seller':d.iloc[g.index].seller_id.to_numpy(),'g':g.values}).groupby('seller').g.agg(['sum','size']).to_numpy()
    rng=np.random.default_rng(105);sim=[]
    for i in range(5000):
        ix=rng.integers(len(a),size=len(a));sim.append(a[ix,0].sum()/a[ix,1].sum())
    return np.quantile(sim,[.025,.975]).tolist()
def main():
    x=load();m=masks(d.iloc[x.idx]);rows=[]
    for base in ['I','T']:
        for c in x:
            if not (c.startswith(base+'_') or c.startswith('raw_')):continue
            family='kernel' if '_kernel_' in c else 'boost' if '_boost_' in c else 'temporal' if '_time_' in c else 'raw'
            for segment,mask in m.items():
                for w in [.1,.2,.3,.5,.75,1.]:
                    p=x[base]+w*mask*(x[c]-x[base])
                    rows.append([base,family,c,segment,w,int(mask.sum()/2),*metrics(x,p,base)])
    r=pd.DataFrame(rows,columns=['base','family','expert','segment','weight','n_unique','mae','gain','wins','seed1','seed2'])
    r.to_csv(OUT/'P105_all_results.csv',index=False)
    print('GLOBAL');print(r[r.segment=='global'].loc[r[r.segment=='global'].groupby(['base','family']).gain.idxmax()].to_string(index=False))
    print('BEST STRICT');print(r[(r.wins>=8)&(r.seed1>0)&(r.seed2>0)].sort_values('gain',ascending=False).head(36).to_string(index=False))
    print('BEST BY SEGMENT');print(r.loc[r.groupby(['base','segment']).gain.idxmax()].to_string(index=False))
    # Build conservative shared candidate only from pre-specified disjoint regimes.
    selected=[];audit=[]
    for segment in ['firm','dealer_known','private_known','dealer_miss','private_miss']:
        a=r[(r.base=='I')&(r.segment==segment)].copy();b=r[(r.base=='T')&(r.segment==segment)].copy()
        a['rule']=a.expert.str.replace('^I_','',regex=True);b['rule']=b.expert.str.replace('^T_','',regex=True)
        ab=a.merge(b,on=['segment','rule','weight'],suffixes=('_I','_T'))
        ab=ab[(ab.wins_I>=7)&(ab.wins_T>=7)&(ab.seed1_I>0)&(ab.seed2_I>0)&(ab.seed1_T>0)&(ab.seed2_T>0)&(ab.weight<=.5)]
        if ab.empty:continue
        ab['score']=ab[['gain_I','gain_T']].min(axis=1)
        # Require improvement of at least .001 aggregate in each variant.
        ab=ab.sort_values('score',ascending=False)
        for _,z in ab.head(5).iterrows():
            if z.score<.001:break
            ci={}
            for base in ['I','T']:
                v=x[base]+z.weight*m[segment]*(x[z['expert_'+base]]-x[base]);ci[base]=boot(x,v,base)
            audit.append({'segment':segment,'rule':z.rule,'weight':z.weight,'gain_I':z.gain_I,'gain_T':z.gain_T,'CI':ci})
            if min(ci['I'][0],ci['T'][0])>0:
                selected.append([segment,z.rule,float(z.weight)]);break
    out={'rules':selected,'audit':audit,'metrics':{}}
    for base in ['I','T']:
        p=x[base].copy()
        for seg,name,w in selected:
            c=name if name.startswith('raw_') else base+'_'+name
            p+=w*m[seg]*(x[c]-x[base])
        x['P105_'+base]=p
        out['metrics'][base]={'mae':metrics(x,p,base)[0],'gain':metrics(x,p,base)[1],'wins':metrics(x,p,base)[2],'seed_gains':metrics(x,p,base)[3:],'bootstrap_95':boot(x,p,base)}
    (OUT/'P105_selection.json').write_text(json.dumps(out,indent=2))
    for s in SEEDS:x.loc[x.seed==s,['idx','id','fold','y','I','T','P105_I','P105_T']].to_csv(OUT/f'oof_P105_{s}.csv',index=False)
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
