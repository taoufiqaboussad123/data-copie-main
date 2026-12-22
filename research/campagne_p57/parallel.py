"""Planification parallèle des plis groupés restants, sans changement statistique."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import json
import subprocess
import sys
import time

OUT=Path(__file__).resolve().parent


def run(j,deadline):
    if (OUT/f'group_{j}.npz').exists(): return 'already_saved'
    try:
        subprocess.run([sys.executable,'-B','-m','research.campagne_p57.worker','group',str(j)],
                       check=True,timeout=max(1,deadline-time.perf_counter()))
        return 'finished_or_already_running'
    except subprocess.TimeoutExpired: return 'timeout'
    except subprocess.CalledProcessError: return 'error'


if __name__=='__main__':
    start=time.perf_counter(); deadline=start+750; results={}
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures={pool.submit(run,j,deadline):j for j in range(2,6)}
        for f in as_completed(futures):
            j=futures[f]; results[str(j)]=f.result(); print('pli parallèle',j,results[str(j)],flush=True)
    (OUT/'parallel_execution.json').write_text(json.dumps({'seconds':time.perf_counter()-start,
        'status':results,'workers':3,'deadline_seconds':750},indent=2),encoding='utf8')
