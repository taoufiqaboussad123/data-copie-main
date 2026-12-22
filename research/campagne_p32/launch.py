"""Hard wall-clock limit across pilot and full run, including Python startup."""
from pathlib import Path
import json, subprocess, sys, time
OUT=Path(__file__).resolve().parent
start=time.perf_counter(); deadline=start+1500
for stage in ('pilot','full'):
    with (OUT/f'{stage}.log').open('w',encoding='utf-8') as log:
        subprocess.run([sys.executable,'-B',str(OUT/'run.py'),stage],stdout=log,stderr=subprocess.STDOUT,
                       timeout=max(1,deadline-time.perf_counter()),check=True)
    if stage=='pilot' and not json.loads((OUT/'pilot.json').read_text())['go']:
        raise RuntimeError('Pilot projects excessive cost; no external training started')
(OUT/'wall.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,limit_seconds=1500)),encoding='utf-8')
