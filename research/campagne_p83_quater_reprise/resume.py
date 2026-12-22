"""Reprise P83-quater, sans recalcul des quatre plis archivés."""
import os,sys,time,json,hashlib,shutil,subprocess
from pathlib import Path
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
OLD=ROOT/'research/campagne_p83_quater'
SEEDS=(84471613,84471614)
DONE=[(s,f) for s in SEEDS for f in (1,2)]
TODO=[(s,f) for f in (3,4,5) for s in SEEDS]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,obj): (OUT/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf8')
def name(s,f): return f'fold_{s}_{f}.npz'

def prepare():
    sys.path.insert(0,str(ROOT))
    from research.campagne_p83_quater import run as q
    d=q.load(); np=q.np
    assert not (OUT/'integrite.json').exists()
    hashes={}
    for s,f in DONE:
        p=OLD/name(s,f)
        it,iv=list(q.KFold(5,shuffle=True,random_state=s).split(d))[f-1]
        with np.load(p,allow_pickle=False) as z:
            assert np.array_equal(z['idx'],iv) and np.array_equal(z['train_idx'],it)
            assert np.array_equal(z['id'],d.id.iloc[iv].to_numpy(dtype=str))
            for k in ('S11','T3','T4'):
                assert np.isfinite(z[k]).all() and ((z[k]>=0)&(z[k]<=100)).all()
            assert np.max(abs(z['T4']-.5*z['S11']-.5*z['T3']))<1e-10
            assert np.isfinite(z['pit_train']).all() and ((z['pit_train']>=0)&(z['pit_train']<=1)).all()
            assert ((z['neighbors']>=0)&(z['neighbors']<=20)).all()
            firm=d.price_firm.iloc[iv].eq(1).to_numpy()
            assert np.array_equal(z['T3'][firm],z['S11'][firm])
        hashes[str(p.relative_to(ROOT)).replace('\\','/')]=sha(p)
        dest=OUT/p.name
        if dest.exists(): raise FileExistsError(dest)
        shutil.copy2(p,dest)
        assert sha(dest)==sha(p)
    inputs=['data/train.csv','research/campagne_p83_quater/run.py',
            'research/campagne_p83_quater/MANIFESTE.md',
            'research/campagne_p83_bis/pilote.py','research/campagne_p83_ter/run.py',
            'research/campagne_p83_quater_reprise/resume.py']
    for rel in inputs: hashes[rel]=sha(ROOT/rel)
    write('integrite.json',dict(status='verified',original_hashes=hashes,
        note='Empreintes établies à la reprise. Contrôles structurels et numériques réussis.'))

def check():
    m=json.loads((OUT/'integrite.json').read_text(encoding='utf8'))
    for rel,h in m['original_hashes'].items():
        if sha(ROOT/rel)!=h: raise RuntimeError(f'Entrée modifiée {rel}')
    for s,f in DONE:
        if sha(OUT/name(s,f))!=sha(OLD/name(s,f)): raise RuntimeError('Copie modifiée')

def supervise():
    check()
    for s,f in TODO:
        if (OUT/name(s,f)).exists(): raise FileExistsError(name(s,f))
    jobs=TODO.copy(); active={}; start=time.perf_counter()
    def stop():
        for proc,log in active.values():
            if proc.poll() is None: proc.terminate()
            proc.wait(); log.close()
    try:
        while jobs or active:
            if time.perf_counter()-start>1700:
                stop(); write('status.json',dict(status='timeout',seconds=time.perf_counter()-start)); return 2
            for job,(proc,log) in list(active.items()):
                if proc.poll() is None: continue
                log.close(); del active[job]
                if proc.returncode:
                    stop(); write('status.json',dict(status='failed',job=job,code=proc.returncode)); return 1
                print('Pli terminé',job,round(time.perf_counter()-start,1),'s',flush=True)
            while jobs and len(active)<2:
                s,f=jobs.pop(0); log=(OUT/f'worker_{s}_{f}.log').open('w',encoding='utf8')
                proc=subprocess.Popen([sys.executable,'-B','-X','utf8',str(Path(__file__).resolve()),
                    '--worker',str(s),str(f)],stdout=log,stderr=subprocess.STDOUT)
                active[(s,f)]=(proc,log)
            time.sleep(.5)
        remaining=max(1,1770-(time.perf_counter()-start))
        p=subprocess.run([sys.executable,'-B','-X','utf8',str(Path(__file__).resolve()),'--analyze'],
                         timeout=remaining)
        if p.returncode: return p.returncode
        write('status.json',dict(status='complete',seconds=time.perf_counter()-start))
        return 0
    finally:
        if active: stop()

if __name__=='__main__' and '--supervise' in sys.argv: sys.exit(supervise())
sys.path.insert(0,str(ROOT))
if __name__=='__main__':
    if '--prepare' in sys.argv: prepare()
    elif '--worker' in sys.argv:
        from research.campagne_p83_quater import run as q
        q.OUT=OUT
        s,f=map(int,sys.argv[-2:])
        assert (s,f) in TODO
        q.worker(s,f)
    elif '--analyze' in sys.argv:
        check()
        from research.campagne_p83_quater import run as q
        q.OUT=OUT
        q.analyze()
        check()
    else: raise SystemExit('Option requise')
