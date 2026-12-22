"""P109 fixed specialist route, extension of P108, no new hyperparameter search."""
import sys,os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'p108_work'))
from cdf_boost import features,train,GRID,median,SHA
import pandas as pd,numpy as np,hashlib,json,time
from concurrent.futures import ProcessPoolExecutor
OUT=ROOT/'p109_work'
def job(j):
    f=j['fold'];it=np.array(j['train_idx']);iv=np.array(j['valid_idx'])
    if f in (1,3):return
    assert not (OUT/f'group_{f}.csv').exists()
    t=time.time();path=ROOT/'artifacts/data/train.csv'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==SHA
    d=pd.read_csv(path,usecols=lambda c:c!='n_messages');tr,q=d.iloc[it],d.iloc[iv]
    assert not set(tr.seller_id)&set(q.seller_id)
    A,B,Z,V=features(tr.drop(columns='discount'),q.drop(columns='discount'))
    F,info=train(A,B,Z,V,tr.discount.to_numpy(),108+f,modes=[('crps',.20)])
    F=F['boost_crps']
    with np.load(ROOT/f'p106_work/group_cdf_{f}.npz') as z:
        assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv) and np.allclose(z['grid'],GRID)
        base=z['pool_control'].astype(float)
    ref=pd.read_csv(ROOT/'deliverables/P106/P106_grouped_oof.csv').set_index('idx').loc[iv]
    assert np.array_equal(ref.id,q.id) and np.allclose(ref.y,q.discount)
    assert np.max(abs(median(base)-ref.pool_control))<1e-4
    mask=((q.km.notna()&q.reg_year.le(2007))|(q.km.isna()&q.price_firm.eq(0))).to_numpy()
    pooled=.5*(F+base)
    routed=np.where(mask[:,None],pooled,base)
    pred=np.where(mask,median(pooled),ref.pool_control.to_numpy())
    assert np.max(abs(pred-median(routed)))<1e-4
    o=pd.DataFrame(dict(idx=iv,id=q.id.to_numpy(),fold=f,y=q.discount.to_numpy(),P106=ref.pool_control.to_numpy(),boost_crps=median(F),boost_crps_pool=median(pooled),mask=mask,P109=pred))
    o.to_csv(OUT/f'group_{f}.csv',index=False)
    np.savez_compressed(OUT/f'group_cdf_{f}.npz',it=it,iv=iv,grid=GRID,boost_crps=F.astype('float32'),route=routed.astype('float32'))
    info['seconds']=time.time()-t;(OUT/f'group_{f}.json').write_text(json.dumps(info,indent=2))
    print(f,round(info['seconds'],1),mask.sum(),float(abs(o.y-o.P106).mean()),float(abs(o.y-o.P109).mean()),flush=True)
if __name__=='__main__':
    js=json.loads((ROOT/'deliverables/P106/group_folds.json').read_text())
    with ProcessPoolExecutor(max_workers=3) as ex:list(ex.map(job,[j for j in js if j['fold'] in [2,4,5]]))
