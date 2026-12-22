"""Snapshot evaluation, distinguish partial from complete experiments."""
import sys,os,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
import numpy as np,pandas as pd
SEEDS=[84471613,84471614];FAMS=['latent','mnar','jointfield','anchorcal','quantfield','pitfield','targetfield']
def main():
    O=ROOT/'deliverables/P101';O.mkdir(exist_ok=True);W=ROOT/'p101_work';d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    refs={s:pd.read_csv(ROOT/f'deliverables/P100/oof_{s}.csv').set_index('idx') for s in SEEDS}
    allrows=[];statuses=[];overlap=[]
    for fam in FAMS:
        rows=[];done=[]
        for s in SEEDS:
            for f in range(1,6):
                path=W/f'{fam}_{s}_{f}.csv'
                if not path.exists():continue
                try:
                    a=pd.read_csv(path);r=refs[s].loc[a.idx];assert len(a)==1000 and a.idx.is_unique and np.allclose(a.y,r.y) and np.allclose(a.P100,r.P100)
                    assert np.isfinite(a.select_dtypes('number')).all().all()
                except Exception as e:
                    print('incomplete or invalid',path,e);continue
                a['seed']=s;rows.append(a);done.append([s,f])
        statuses.append({'family':fam,'completed':len(done),'total':10,'missing':[[s,f] for s in SEEDS for f in range(1,6) if [s,f] not in done]})
        if not rows:continue
        x=pd.concat(rows,ignore_index=True);q=d.iloc[x.idx];f=q.price_firm.eq(1).to_numpy();p=q.seller_type.eq('private').to_numpy();m=q.km.isna().to_numpy();age=(2019-q.reg_year>=12).to_numpy()
        masks={'global':np.ones(len(x),bool),'firm':f,'dealer_flex':~f&~p,'private_flex_known':~f&p&~m,'private_flex_missing':~f&p&m,'hard':age|m,'old_km_known':age&~m,'km_missing':m}
        y=x.y.to_numpy();base=x.P100.to_numpy();be=abs(y-base)
        for c in x.columns:
            if c in ['idx','fold','y','P100','seed']:continue
            for seg,mask in masks.items():
                for w in [.1,.15,.2,.3,.4,.5,.75,1.]:
                    pred=base+w*mask*(x[c].to_numpy()-base);err=abs(y-pred);gain=be-err
                    fs=pd.Series(gain).groupby([x.seed,x.fold]).mean();gs=pd.Series(gain).groupby(x.seed).mean()
                    allrows.append([fam,c,seg,w,len(done),len(x),int(mask.sum()),be.mean(),err.mean(),gain.mean(),gain[mask].mean(),int(sum(fs>0)),gs.get(SEEDS[0],np.nan),gs.get(SEEDS[1],np.nan)])
    a=pd.DataFrame(allrows,columns=['family','expert','segment','weight','folds_done','n_rows','segment_rows','baseline_mae','mae','gain','segment_gain','wins','gain_seed1','gain_seed2']);a.to_csv(O/'P101_checkpoint_results.csv',index=False)
    pd.DataFrame([{'family':s['family'],'folds_done':s['completed'],'total':s['total'],'missing':str(s['missing'])} for s in statuses]).to_csv(O/'P101_status.csv',index=False)
    (O/'status.json').write_text(json.dumps(statuses,indent=2))
    print(pd.DataFrame(statuses).to_string(index=False))
    for seg in ['global','dealer_flex','old_km_known','private_flex_missing','hard']:
        print(seg,a[(a.folds_done==10)&(a.segment==seg)].sort_values('gain',ascending=False).head(5).to_string(index=False))
    print('partial results; not comparable to all 10 folds')
    print(a[(a.folds_done<10)&a.segment.isin(['global','dealer_flex','old_km_known'])].sort_values('gain',ascending=False).groupby(['family','segment']).head(1).to_string(index=False))
if __name__=='__main__':main()
