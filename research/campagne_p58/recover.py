"""Rejoue les plis antérieurs à la correction du score interne."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import json
import subprocess
import sys
import time

OUT=Path(__file__).resolve().parent
start=time.perf_counter(); deadline=start+850


def run(task):
    p,j=task
    if (OUT/'validated'/f'{p}_{j}.npz').exists(): return 'saved'
    try:
        subprocess.run([sys.executable,'-B','-m','research.campagne_p58.worker',p,str(j)],
                       check=True,timeout=max(1,deadline-time.perf_counter()))
        return 'saved'
    except subprocess.TimeoutExpired: return 'timeout'
    except subprocess.CalledProcessError: return 'error'


if __name__=='__main__':
    tasks=[('random',j) for j in range(1,6)]+[('group',j) for j in range(1,4)]
    status={}
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs={pool.submit(run,t):t for t in tasks}
        for f in as_completed(jobs):
            p,j=jobs[f]; status[f'{p}_{j}']=f.result(); print('reprise',p,j,status[f'{p}_{j}'],flush=True)
    (OUT/'recovery_execution.json').write_text(json.dumps({'seconds':time.perf_counter()-start,'status':status},indent=2),encoding='utf8')
