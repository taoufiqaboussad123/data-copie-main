"""Run on the ORIGINAL repository and environment, not on the P105 sandbox.
Recover P83 external distributions only if T3 parity passes at 1e-8.
Never overwrite P83. No training of corrections or submission.
Example: python p106_capture_cdf.py --root . --out p106_cdf --seed 84471613 --fold 1
"""
import argparse, hashlib, json, sys, platform, importlib.metadata, time
from pathlib import Path
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed',type=int,choices=[84471613,84471614],default=84471613);p.add_argument('--fold',type=int,choices=range(1,6),default=1)
    a=p.parse_args();root=a.root.resolve();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    tag=f'{a.seed}_{a.fold}'
    report=out/f'parity_{tag}.json';cdf=out/f'cdf_{tag}.npz'
    if report.exists() or cdf.exists():raise FileExistsError('Use new output folder; no overwrite.')
    # historical import order; do not substitute library versions.
    sys.path.insert(0,str(root))
    from research.campagne_p83_bis import pilote as b
    from research.campagne_p83_ter.run import local_geometry
    from research.submission8.prepare import predict as s8_predict
    import numpy as np,pandas as pd
    from threadpoolctl import threadpool_info
    path=root/'data/train.csv'
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha(path)=='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
    arc=root/f'research/campagne_p83_quater_reprise/fold_{tag}.npz'
    d=pd.read_csv(path,usecols=lambda c:c!='n_messages')
    z=np.load(arc,allow_pickle=False);it,iv=z['train_idx'],z['idx']
    assert len(it)==4000 and len(iv)==1000 and not np.intersect1d(it,iv).size
    tr=d.iloc[it].copy().reset_index(drop=True);q=d.iloc[iv].copy().reset_index(drop=True)
    assert np.array_equal(q.id.to_numpy(str),z['id']);q['discount']=np.nan
    b.p28.DEADLINE=float('inf')
    ext=b.p28.raw(tr,q,a.fold)
    mask=q.price_firm.eq(0).to_numpy()
    t3=b.quantile(ext,z['local_level']);err=abs(t3[mask]-z['T3'][mask])
    assert np.isfinite(err).all()
    passed=bool(np.max(err)<=1e-8)
    info={'status':'pass' if passed else 'fail','seed':a.seed,'fold':a.fold,'tolerance':1e-8,'n_negotiable':int(mask.sum()),'max_abs':float(err.max()),'mean_abs':float(err.mean()),'n_divergent':int((err>1e-8).sum()),'train_sha256':sha(path),'archive_sha256':sha(arc),'python':platform.python_version(),'platform':platform.platform(),'packages':{k:importlib.metadata.version(k) for k in ['numpy','pandas','scipy','scikit-learn','lightgbm']},'threads':threadpool_info(),'p28_imported_source':str(Path(b.p28.__file__).resolve().relative_to(root)),'p22_n_jobs':b.p22.PARAMS.get('n_jobs'),'source_sha256':{str(x.relative_to(root)):sha(x) for x in [root/'research/campagne_p28/run.py',Path(b.p28.__file__).resolve(),root/'research/campagne_p22/run.py',root/'research/campagne_p83_bis/pilote.py',root/'research/campagne_p83_quater/run.py']}}
    report.write_text(json.dumps(info,indent=2,default=str),encoding='utf-8')
    print(json.dumps(info,indent=2,default=str))
    if not passed:
        raise RuntimeError('Parity failed. No exact CDF saved. Diagnose environment/source/ordering.')
    # P0, conditional mass at .3, and positive-tail quantiles reconstruct raw CDF.
    # One-point T3 parity is necessary, not sufficient to prove full CDF identity.
    np.savez_compressed(cdf,idx=iv,train_idx=it,id=z['id'],local_level=z['local_level'],pit_train=z['pit_train'],T3=z['T3'],S11=z['S11'],T4=z['T4'],levels=b.p22.LEVELS,**ext)
    print('CDF captured; T3 numerical parity passed. Full historical CDF equality still unproven without original raw archive.')
if __name__=='__main__':main()
