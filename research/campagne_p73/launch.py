"""Orchestration avec délai mural strict et sauvegarde indépendante par pli."""
from pathlib import Path
import json
import subprocess
import sys
import time

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]

def main():
    start=time.monotonic()
    deadline=start+2300
    status=OUT/"status.json"
    if status.exists() or list(OUT.glob("fold_*.npz")):
        raise FileExistsError("P73 existe déjà")
    completed=[]
    def save(state,detail=None):
        status.write_text(json.dumps(dict(state=state,completed=completed,detail=detail,
            seconds=time.monotonic()-start),indent=2),encoding="utf8")
    save("running")
    try:
        with (OUT/"workers.log").open("x",encoding="utf8") as log:
            for seed in (730001,730002):
                for fold in range(1,6):
                    remaining=deadline-time.monotonic()
                    if remaining<=0: raise TimeoutError("Budget P73")
                    print("START",seed,fold,flush=True)
                    subprocess.run([sys.executable,"-B","-X","utf8","-m",
                        "research.campagne_p73.worker",str(seed),str(fold)],
                        cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=remaining)
                    completed.append([seed,fold]); save("running")
                    print("DONE",seed,fold,flush=True)
        save("complete")
    except Exception as e:
        save("stopped",repr(e))
        raise

if __name__=="__main__": main()
