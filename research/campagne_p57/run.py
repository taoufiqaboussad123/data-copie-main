"""Orchestration avec limite temporelle et sauvegarde par pli."""
from pathlib import Path
import json
import subprocess
import sys
import time

OUT=Path(__file__).resolve().parent


def main():
    start=time.perf_counter(); deadline=start+1120
    status=[]
    for protocol in ('random','group'):
        for j in range(1,6):
            if (OUT/f'{protocol}_{j}.npz').exists():
                status.append([protocol,j,'already_saved']); continue
            remaining=deadline-time.perf_counter()
            if remaining<=0: break
            try:
                subprocess.run([sys.executable,'-B','-m','research.campagne_p57.worker',protocol,str(j)],
                               check=True,timeout=remaining)
                status.append([protocol,j,'complete'])
            except subprocess.TimeoutExpired:
                status.append([protocol,j,'timeout']); break
            except subprocess.CalledProcessError:
                status.append([protocol,j,'error']); break
        if time.perf_counter()>=deadline: break
    elapsed=time.perf_counter()-start
    (OUT/'execution.json').write_text(json.dumps({'seconds':elapsed,'status':status,'worker_budget':1120},indent=2),encoding='utf8')
    print('Fin des workers',round(elapsed,1),'s',flush=True)


if __name__=='__main__': main()
