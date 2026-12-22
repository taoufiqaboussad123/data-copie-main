"""Pilote P63-A. Requiert PyTorch installé après autorisation explicite."""
import argparse
import ctypes
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
CPU_LIMIT=None
if ('--device' in sys.argv and sys.argv[sys.argv.index('--device')+1:sys.argv.index('--device')+2]==['cpu']) or '--device=cpu' in sys.argv:
    from cpu_limit import limit_to_half
    CPU_LIMIT=limit_to_half()
import numpy as np
from data import ROOT, Encoder, inner_split, load, outer_split

HERE=Path(__file__).resolve().parent


def peak_ram_bytes():
    if os.name!='nt': return None
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[
            (n,ctypes.c_size_t) for n in ('PeakWorkingSetSize','WorkingSetSize',
             'QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage',
             'QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
    kernel=ctypes.windll.kernel32; psapi=ctypes.windll.psapi
    kernel.GetCurrentProcess.restype=wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
    c=Counters(); c.cb=ctypes.sizeof(c)
    return int(c.PeakWorkingSetSize) if psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(),ctypes.byref(c),c.cb) else None


def write_json(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',action='store_true',help='Autorise explicitement le pilote')
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    args=parser.parse_args()
    if not args.run: parser.error('Ajouter --run uniquement après autorisation du pilote.')
    import torch
    from torch import nn
    from model import FTTransformer
    cfg=json.loads((HERE/'config.json').read_text(encoding='utf8'))
    if args.device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA indisponible. Aucun repli automatique.')
    torch.set_num_threads(min(4,CPU_LIMIT or 4)); torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.mha.set_fastpath_enabled(False)
    if args.device=='cuda':
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    start=time.monotonic(); cpu_start=time.process_time(); deadline=start+cfg['max_seconds']
    if args.device=='cuda': torch.cuda.reset_peak_memory_stats()
    out=HERE/'pilot_fold1'; out.mkdir(exist_ok=False)
    history=[]; refit_history=[]
    def check():
        if time.monotonic()>=deadline: raise TimeoutError('Budget de 600 s atteint')
    def seed(s):
        random.seed(s); np.random.seed(s); torch.manual_seed(s)
        if args.device=='cuda': torch.cuda.manual_seed_all(s)
    def tensors(enc,d,indices):
        a,b=enc.transform(d.iloc[indices]); y=d.discount.to_numpy(float)[indices]
        if not np.isfinite(y).all(): raise ValueError('Cibles manquantes')
        return (torch.as_tensor(a,device=args.device),torch.as_tensor(b,device=args.device),
                torch.as_tensor(y,dtype=torch.float32,device=args.device))
    def construct(enc,y,s):
        seed(s)
        sizes=[len(enc.vocab[c])+2 for c in enc.vocab]
        net=FTTransformer(len(enc.numeric)*2,sizes,cfg,float(np.median(y))).to(args.device)
        opt=torch.optim.AdamW(net.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
        return net,opt
    def predict(net,x):
        net.eval(); result=[]
        with torch.no_grad():
            for k in range(0,len(x[0]),cfg['batch_size']):
                check(); sl=slice(k,k+cfg['batch_size'])
                result.append(net(x[0][sl],x[1][sl]).clamp(0,100).cpu().numpy())
        return np.concatenate(result)
    def epoch(net,opt,x,rng):
        net.train(); order=rng.permutation(len(x[0])); loss_sum=0
        for k in range(0,len(order),cfg['batch_size']):
            check(); ix=torch.as_tensor(order[k:k+cfg['batch_size']],device=args.device)
            opt.zero_grad(set_to_none=True)
            loss=nn.functional.l1_loss(net(x[0][ix],x[1][ix]),x[2][ix])
            if not torch.isfinite(loss): raise ValueError('Perte non finie')
            loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.0); opt.step()
            loss_sum+=float(loss.detach().cpu())*len(ix)
        return loss_sum/len(order)
    try:
        d,opts=load(); train,val=outer_split(len(d),cfg['outer_seed'],cfg['outer_fold'])
        with np.load(ROOT/'research/campagne_p45/oof_aligned.npz',allow_pickle=False) as z:
            if not np.array_equal(z['id'],d.id.to_numpy()): raise ValueError('IDs S11 désalignés')
            if not np.array_equal(np.flatnonzero(z['fold']==cfg['outer_fold']),val):
                raise ValueError('Plis S11 désalignés')
            baseline=z['adaptive'][val].copy()
        fit,cal=inner_split(train,cfg['inner_seed'],cfg['inner_fraction'])
        enc=Encoder(opts,cfg['min_category_count']).fit(d.iloc[fit])
        x=tensors(enc,d,fit); v=tensors(enc,d,cal)
        net,opt=construct(enc,d.discount.to_numpy(float)[fit],cfg['model_seed'])
        rng=np.random.default_rng(cfg['model_seed']); best=float('inf'); best_epoch=0
        for e in range(1,cfg['max_epochs']+1):
            loss=epoch(net,opt,x,rng)
            pred=predict(net,v); score=float(abs(pred-v[2].cpu().numpy()).mean())
            history.append(dict(epoch=e,train_batch_mae=loss,inner_mae=score))
            if score<best: best=score; best_epoch=e
            write_json(out/'inner_history.json',history)
            if e-best_epoch>=cfg['patience']: break
        inner_seconds=time.monotonic()-start
        del net,opt,x,v
        if args.device=='cuda': torch.cuda.empty_cache()
        enc=Encoder(opts,cfg['min_category_count']).fit(d.iloc[train])
        x=tensors(enc,d,train)
        net,opt=construct(enc,d.discount.to_numpy(float)[train],cfg['model_seed'])
        rng=np.random.default_rng(cfg['model_seed'])
        for e in range(1,best_epoch+1):
            refit_history.append(dict(epoch=e,train_batch_mae=epoch(net,opt,x,rng)))
            write_json(out/'refit_history.json',refit_history)
        v=tensors(enc,d,val); pred=predict(net,v); y=d.discount.to_numpy(float)[val]
        if not np.isfinite(pred).all(): raise ValueError('Prédictions non finies')
        gains=abs(y-baseline)-abs(y-pred)
        q=d.iloc[val]; masks={'all':np.ones(len(val),bool),'firm':q.price_firm.to_numpy()==1,
            'flexible':q.price_firm.to_numpy()==0,'old_flexible_km_missing':
            (q.reg_year.to_numpy()<=2011)&(q.price_firm.to_numpy()==0)&q.km.isna().to_numpy()}
        for col in ['seller_type']:
            for value in q[col].dropna().unique(): masks[f'{col}={value}']=q[col].to_numpy()==value
        masks['photos_0_2']=q.n_photos.to_numpy()<=2
        masks['photos_3_5']=(q.n_photos.to_numpy()>=3)&(q.n_photos.to_numpy()<=5)
        masks['photos_6plus']=q.n_photos.to_numpy()>=6
        segments={k:dict(n=int(m.sum()),s11_mae=float(abs(y[m]-baseline[m]).mean()),
            model_mae=float(abs(y[m]-pred[m]).mean()),gain=float(gains[m].mean())) for k,m in masks.items() if m.any()}
        _,codes=np.unique(q.seller_id.fillna('__missing__').to_numpy(str),return_inverse=True)
        sums=np.bincount(codes,weights=gains); counts=np.bincount(codes); ng=len(counts)
        brng=np.random.default_rng(cfg['bootstrap_seed']); draws=[]
        for _ in range(cfg['bootstrap_draws']):
            ix=brng.integers(0,ng,size=ng); draws.append(sums[ix].sum()/counts[ix].sum())
        check()
        write_json(out/'encoder.json',enc.state())
        torch.save(net.state_dict(),out/'model.pt')
        np.savez_compressed(out/'predictions.npz',idx=val,pred=pred,s11=baseline)
        hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                [HERE/'config.json',HERE/'data.py',HERE/'model.py',HERE/'pilot.py',HERE/'cpu_limit.py']}
        result=dict(status='completed',config=cfg,device=args.device,torch_version=torch.__version__,
            cuda_runtime=torch.version.cuda,gpu=torch.cuda.get_device_name(0) if args.device=='cuda' else None,
            best_epoch=best_epoch,inner_best_mae=best,segments=segments,
            gain_ci95=np.quantile(draws,[.025,.975]).tolist(),seconds=time.monotonic()-start,
            inner_seconds=inner_seconds,cpu_affinity_limit=CPU_LIMIT,cpu_threads=torch.get_num_threads(),
            cpu_seconds=time.process_time()-cpu_start,peak_ram_bytes=peak_ram_bytes(),
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated() if args.device=='cuda' else None,
            peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved() if args.device=='cuda' else None,
            source_sha256=hashes)
        write_json(out/'results.json',result); print(json.dumps(result,ensure_ascii=False))
    except Exception as exc:
        write_json(out/'status.json',dict(status='incomplete',error=type(exc).__name__,
                   message=str(exc),seconds=time.monotonic()-start))
        raise


if __name__=='__main__': main()
