"""P69: technical pilot, one development fold, then gated extension."""
from model import limit_cpu
CPU=limit_cpu()
from pathlib import Path
import hashlib, json, time, traceback
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from model import Model

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
RUN=OUT/'v2'
RUN.mkdir(exist_ok=True)
SHA='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
KINDS=['A0','A1','Asep','A2']
def dump(name,obj):
    (RUN/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf8')

def fit_all(train,query,deadline,tag):
    preds={}; info={}
    for kind in KINDS:
        start=time.perf_counter(); print(tag,kind,'start',flush=True)
        model=Model(kind,deadline).fit(train)
        pred,p0,pm=model.predict(query)
        preds[kind]=pred; preds[kind+'_p0']=p0; preds[kind+'_pm']=pm
        info[kind]=dict(**model.info,seconds=time.perf_counter()-start)
        print(tag,kind,'done',round(info[kind]['seconds'],1),flush=True)
        dump(f'{tag}_fit.json',info)
    return preds,info

def density(train,query):
    n=np.zeros(len(query),int)
    for city,ix in query.groupby('city').indices.items():
        ref=train[train.city.eq(city)&train.price_firm.eq(0)]
        if len(ref):
            tree=cKDTree(ref[['lat','lon']].to_numpy(float))
            n[ix]=tree.query_ball_point(query.iloc[ix][['lat','lon']].to_numpy(float),r=.04,return_length=True)
    return n

def main():
    start=time.perf_counter(); deadline=start+2320
    path=ROOT/'data/train.csv'; assert hashlib.sha256(path.read_bytes()).hexdigest()==SHA
    d=pd.read_csv(path,usecols=lambda c:c!='n_messages')
    assert len(d)==5000 and d.id.is_unique and d.discount.between(0,100).all()
    with np.load(ROOT/'research/campagne_p45/oof_aligned.npz',allow_pickle=False) as z:
        assert np.array_equal(z['id'],d.id.to_numpy(dtype=str)); baseline=z['adaptive'].copy(); folds=z['fold'].copy()
    splits=list(KFold(5,shuffle=True,random_state=220319).split(d))
    for j,(_,iv) in enumerate(splits,1): assert np.array_equal(np.flatnonzero(folds==j),iv)
    it,_=splits[0]; fit=it[d.price_firm.to_numpy()[it]==0]
    ia,ib=train_test_split(fit,test_size=.25,random_state=690001,shuffle=True)
    technical_deadline=min(deadline,time.perf_counter()+440)
    internal_query=d.iloc[ib].copy(); internal_query['discount']=np.nan
    _,technical=fit_all(d.iloc[ia].copy(),internal_query,technical_deadline,'technical')
    tech_seconds=time.perf_counter()-start
    projection=tech_seconds+sum(v['seconds'] for v in technical.values())*(len(fit)/len(ia))**1.5*5
    dump('technical_summary.json',dict(seconds=tech_seconds,projected_total_seconds=projection,
        cpu_affinity=CPU,train_n=len(ia),query_n=len(ib),seed=690001,models=technical))
    if projection>2350:
        dump('status.json',dict(status='stopped_cost_projection',seconds=time.perf_counter()-start,projection=projection)); return
    scores=[]
    for j,(it,iv) in enumerate(splits,1):
        if time.perf_counter()>deadline: raise TimeoutError('P69 total budget')
        t=time.perf_counter(); tr=d.iloc[it].copy(); q=d.iloc[iv].copy()
        flex=q.price_firm.eq(0).to_numpy(); train=tr[tr.price_firm.eq(0)].copy()
        query=q.loc[flex].copy(); query['discount']=np.nan
        pp,info=fit_all(train,query,deadline,f'fold_{j}')
        pred={}
        for kind in KINDS:
            pred[kind]=np.zeros(len(q)); pred[kind][flex]=pp[kind]
            for prob in ('p0','pm'):
                pred[kind+'_'+prob]=np.full(len(q),np.nan)
                pred[kind+'_'+prob][flex]=pp[kind+'_'+prob]
        dens=np.zeros(len(q),int); dens[flex]=density(train,query)
        np.savez_compressed(RUN/f'fold_{j}.npz',idx=iv,s11=baseline[iv],density=dens,**pred)
        y=q.discount.to_numpy(float); mae={k:float(abs(y-v).mean()) for k,v in pred.items() if k in KINDS}
        mae['s11']=float(abs(y-baseline[iv]).mean()); scores.append(mae)
        elapsed=time.perf_counter()-start; fold_seconds=time.perf_counter()-t
        dump('progress.json',dict(completed=j,seconds=elapsed,last_fold_seconds=fold_seconds,scores=scores))
        print('fold',j,'MAE',mae,'elapsed',round(elapsed,1),flush=True)
        if j==1:
            gate=mae['s11']-mae['A2']>=.03 and mae['A2']<mae['A0'] and mae['A2']<mae['A1']
            projected=elapsed+4*fold_seconds*1.15
            dump('gate.json',dict(passed=bool(gate),projected_seconds=projected,
                threshold_gain=.03,mae=mae,reason='A2 must beat S11 by .03 and A0/A1'))
            if not gate or projected>2350:
                dump('status.json',dict(status='pilot_not_extended' if not gate else 'stopped_cost_projection',
                    completed=1,seconds=elapsed,projected_seconds=projected)); return
    dump('status.json',dict(status='five_folds_complete',completed=5,seconds=time.perf_counter()-start))

if __name__=='__main__':
    try:
        with threadpool_limits(limits=1): main()
    except Exception as exc:
        dump('error.json',dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()))
        raise
