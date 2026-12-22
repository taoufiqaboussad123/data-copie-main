"""Hard wall-clock cap for pilot and complete P34, including startup."""
from pathlib import Path
import json, subprocess, sys, time
OUT=Path(__file__).resolve().parent
if __name__=='__main__':
    start=time.perf_counter(); deadline=start+1180
    for stage in ('pilot','full'):
        with (OUT/f'{stage}.log').open('w',encoding='utf-8') as log:
            subprocess.run([sys.executable,'-B','-m','research.campagne_p34.run',stage],
                stdout=log,stderr=subprocess.STDOUT,timeout=max(1,deadline-time.perf_counter()),check=True)
        if stage=='pilot' and not json.loads((OUT/'pilot.json').read_text())['go']:
            raise RuntimeError('Budget projection too high; full evaluation not launched')
    (OUT/'wall.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,limit=1180)))
