"""Reproduce only fold 1 for numerical CDF controls, never select a model."""
from model import limit_cpu, Model
CPU=limit_cpu()
from pathlib import Path
import json, time, hashlib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
def main():
    start=time.perf_counter(); deadline=start+120
    path=ROOT/'data/train.csv'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
    d=pd.read_csv(path,usecols=lambda c:c!='n_messages')
    it,iv=next(KFold(5,shuffle=True,random_state=220319).split(d))
    tr=d.iloc[it]; tr=tr[tr.price_firm.eq(0)].copy()
    q=d.iloc[iv].copy(); flex=q.price_firm.eq(0).to_numpy(); q=q.loc[flex].copy(); q['discount']=np.nan
    result={}
    with np.load(OUT/'v2/fold_1.npz',allow_pickle=False) as z, threadpool_limits(limits=1):
        assert np.array_equal(z['idx'],iv)
        for kind in ['A0','A1','Asep','A2']:
            m=Model(kind,deadline).fit(tr); pred,p0,pm=m.predict(q)
            diff=float(abs(pred-z[kind][flex]).max())
            assert diff<1e-9,diff
            result[kind]=dict(max_prediction_difference=diff,**m.info['prediction_checks'])
    result['seconds']=time.perf_counter()-start
    (OUT/'v2/numerical_checks.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
