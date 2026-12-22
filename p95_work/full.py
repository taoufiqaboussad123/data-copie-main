from surrogate import *
from aligned import fit
def run(job):
    s,f=job;d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    parts=[piece(j) for j in jobs_for(s,f,d)]
    if not (ROOT/f'p95_work/oof_{s}_{f}.csv').exists(): evaluate(s,f,parts,d)
    if not (ROOT/f'p95_work/aligned_{s}_{f}.csv').exists():fit(s,f,d)
    return s,f
if __name__=='__main__':
    tasks=[(s,f) for s in (84471613,84471614) for f in range(1,6)]
    with ProcessPoolExecutor(max_workers=8) as ex:
        for job in ex.map(run,tasks):print('finished',job,flush=True)
