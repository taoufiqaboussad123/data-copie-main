import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys, json, hashlib, zipfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'deliverables/P110'))
from p110_fresh_cdf import *
D=ROOT/'p112_work';O=ROOT/'deliverables/P112';SRC=ROOT/'upload/p110_hist_84471613_1.zip'
p=ROOT/'artifacts/data/train.csv';assert hashlib.sha256(p.read_bytes()).hexdigest()==SHA
d=pd.read_csv(p,usecols=lambda c:c!='n_messages')
seeds=[84471613,84471614]
def unpack():
    required={f'p110_hist_{s}_1/{k}' for s in seeds for k in ('fresh_cdf.npz','inner_1.npz','inner_2.npz','inner_3.npz','inner_registry.json','oof.csv','result.json')}
    with zipfile.ZipFile(SRC) as z:
        assert z.testzip() is None
        assert {i.filename for i in z.infolist() if not i.is_dir()}==required
        for name in required:
            target=D/'import'/name;target.parent.mkdir(parents=True,exist_ok=True)
            b=z.read(name)
            if target.exists():assert target.read_bytes()==b
            else:target.write_bytes(b)
    return hashlib.sha256(SRC.read_bytes()).hexdigest()
def pitmed(l,r,w):
    # CDF of weighted mixture of uniform intervals, including point masses.
    w=w/w.sum();lo=0.;hi=1.
    width=r-l
    for _ in range(40):
        m=(lo+hi)/2
        val=np.clip((m-l)/np.maximum(width,1e-14),0,1)
        val=np.where(width<1e-14,m>=l,val)
        if w@val>=.5:hi=m
        else:lo=m
    return hi
def local(tr,q,l,r):
    flex=tr.price_firm.eq(0).to_numpy();sel=np.flatnonzero(flex)
    u=np.full(len(q),pitmed(l[sel],r[sel],np.ones(len(sel))))
    w0=np.full(len(sel),5/len(sel)); xy=tr[['lat','lon']].to_numpy();qx=q[['lat','lon']].to_numpy()
    tcity=tr.city.to_numpy();qcity=q.city.to_numpy();ts=tr.seller_id.to_numpy();qs=q.seller_id.to_numpy()
    for j in np.flatnonzero(q.price_firm.eq(0)):
        dist=np.linalg.norm(xy-qx[j],axis=1)
        m=flex&(tcity==qcity[j])&(ts!=qs[j])&(dist<=.04)
        near=np.flatnonzero(m);near=near[np.argsort(dist[near],kind='stable')][:20]
        if len(near):
            ix=np.r_[sel,near];w=np.r_[w0,np.ones(len(near))]
            u[j]=pitmed(l[ix],r[ix],w)
    return u
def job(seed):
    h=D/f'import/p110_hist_{seed}_1'
    rep=json.loads((h/'result.json').read_text());assert (rep['seed'],rep['fold'],rep['split'],rep['train_sha256'])==(seed,1,'historical',SHA)
    assert rep['cal_global']['success'] and rep['cal_context']['success']
    with np.load(ROOT/f'artifacts/research/campagne_p83_quater_reprise/fold_{seed}_1.npz',allow_pickle=False) as z:a={k:z[k] for k in z.files}
    it,iv=a['train_idx'],a['idx'];assert len(it)==4000 and len(iv)==1000 and np.array_equal(np.sort(np.r_[it,iv]),np.arange(5000))
    tr,q=d.iloc[it],d.iloc[iv]
    assert np.array_equal(a['id'],q.id.to_numpy())
    r=pd.read_csv(h/'oof.csv')
    assert np.array_equal(r.idx,iv) and np.array_equal(r.id,q.id.to_numpy()) and np.allclose(r.y,q.discount,atol=1e-12,rtol=0) and (r.fold==1).all()
    for k,v in rep['mae'].items():assert abs(abs(r.y-r[k]).mean()-v)<1e-11
    b=pd.read_csv(ROOT/f'deliverables/P104/oof_P104_{seed}.csv').set_index('idx').loc[iv]
    assert np.array_equal(b.id,q.id.to_numpy()) and np.allclose(b.y,q.discount) and np.allclose(b.P103T_P104,r.P104T,rtol=0,atol=1e-12)
    with np.load(h/'fresh_cdf.npz',allow_pickle=False) as z:ext={k:z[k] for k in z.files}
    assert np.array_equal(ext['it'],it) and np.array_equal(ext['iv'],iv) and np.array_equal(ext['grid'],GRID)
    levels=ext['levels'];keys=['p0','pm','q','lo','hi','amount']
    raw={k:ext['raw_'+k] for k in keys};v,u=knots(raw,levels)
    for model,level in [('fresh_raw',.5),('fresh_global',expit(-ext['a_global']/ext['b_global'])),('fresh_context',expit(-ext['a_context']/ext['b_context']))]:
        assert np.max(abs(quant(v,u,level)-r[model]))<1e-8
    for k in ['F_raw','F_global','F_context']:
        F=ext[k];assert F.shape==(len(iv),len(GRID)) and np.isfinite(F).all() and (np.diff(F,axis=1)>=-1e-9).all()
    assert np.max(abs(apply(ext['F_raw'],ext['a_context'],ext['b_context'])-ext['F_context']))<1e-8
    assert np.max(abs(apply(ext['F_raw'],ext['a_global'],ext['b_global'])-ext['F_global']))<1e-8
    assert np.max(abs(median(.5*(ext['F_raw']+ext['F_context']))-r.fresh_raw_context_pool))<1e-8
    flex=q.price_firm.eq(0).to_numpy();mask=(q.km.notna()&q.reg_year.le(2007))|(q.km.isna()&q.price_firm.eq(0))
    assert np.max(abs(np.where(mask,.7*r.P104T+.3*r.fresh_context,r.P104T)-r.P104T_fresh_context_route))<1e-8
    reg=json.loads((h/'inner_registry.json').read_text());assert len(reg)==3
    zi={k:np.full((len(it),)+raw[k].shape[1:],np.nan) for k in keys};idx={x:j for j,x in enumerate(it)};seen=[]
    for i,x in enumerate(reg,1):
        ia,ib=np.array(x['train_idx']),np.array(x['valid_idx'])
        assert np.array_equal(np.sort(np.r_[ia,ib]),np.sort(it)) and not (set(d.iloc[ia].seller_id)&set(d.iloc[ib].seller_id))
        with np.load(h/f'inner_{i}.npz',allow_pickle=False) as z:
            assert np.array_equal(z['idx'],ib) and np.array_equal(z['train_idx'],ia) and np.array_equal(z['levels'],levels)
            for k in keys:zi[k][[idx[t] for t in ib]]=z[k]
        seen.extend(ib)
    assert np.array_equal(np.sort(seen),np.sort(it)) and all(np.isfinite(x).all() for x in zi.values())
    V,U2=knots(zi,levels); l,rr=interval(V,U2,tr.discount.to_numpy())
    piterr=max(np.max(abs(l-ext['pit_left'])),np.max(abs(rr-ext['pit_right'])));assert piterr<1e-8
    # P83 wrong left knot at .3 reproduces precisely the single-knot convention incl. interpolation/gaps.
    bw=np.delete(V,2,axis=1);bu=np.delete(U2,2,axis=1)
    wl,wr=interval(bw,bu,tr.discount.to_numpy())
    assert np.array_equal(l[tr.discount.to_numpy()!=.3],wl[tr.discount.to_numpy()!=.3]) or np.max(abs(l[tr.discount.to_numpy()!=.3]-wl[tr.discount.to_numpy()!=.3]))<1e-10
    wrong_q=quant(v,u,local(tr,q,wl,wr));local_q=quant(v,u,local(tr,q,l,rr))
    r['S11']=a['S11'];r['T3']=a['T3'];r['T4']=a['T4']
    r['fresh_local_wrong']=wrong_q;r['fresh_local_correct']=local_q
    r['atom_delta']=np.clip(r.P104T+.5*np.where(flex,local_q-wrong_q,0),0,100)
    r['context_delta']=np.clip(r.P104T+.5*np.where(flex,r.fresh_context-wrong_q,0),0,100)
    r['context_minus_local']=np.clip(r.P104T+.5*np.where(flex,r.fresh_context-local_q,0),0,100)
    r['seller_id']=q.seller_id.to_numpy();r['seed']=seed;r['route_mask']=mask.to_numpy()
    for k in ['atom_delta','context_delta','context_minus_local']:
        assert np.isfinite(r[k]).all() and np.array_equal(r.loc[~flex,k],r.loc[~flex,'P104T'])
    return r,dict(seed=seed,n=len(r),inner_n=len(seen),inner_seller_overlap=0,outer_shared_sellers=len(set(tr.seller_id)&set(q.seller_id)),pit_replay_max=piterr,train_sha256=rep['train_sha256'],status='pass')
def ci(r,g):
    # Repetition: average losses for same idx first, then bootstrap seller clusters.
    z=r[['idx','seller_id']].copy();z['g']=g
    z=z.groupby(['idx','seller_id'],as_index=False).g.mean().groupby('seller_id').g.agg(['sum','size'])
    a=z['sum'].to_numpy();n=z['size'].to_numpy();N=len(a);rg=np.random.default_rng(112000);vals=[]
    for _ in range(50):
        i=rg.integers(0,N,(100,N));vals.extend(a[i].sum(1)/n[i].sum(1))
    return np.quantile(vals,[.025,.975])
if __name__=='__main__':
    print('source_sha',unpack(),flush=True)
    results=[job(s) for s in seeds];r=pd.concat([v[0] for v in results],ignore_index=True);audit=pd.DataFrame([v[1] for v in results]);audit.to_csv(O/'P112_INTEGRITY.csv',index=False)
    r.to_csv(O/'P112_PILOT_OOF.csv',index=False)
    models=['S11','T3','T4','P104T','fresh_raw','fresh_global','fresh_context','fresh_raw_context_pool','P104T_fresh_context_route','fresh_local_wrong','fresh_local_correct','atom_delta','context_delta','context_minus_local']
    out=[]
    for s,rr in [('pooled',r),*list(r.groupby('seed'))]:
        for m in models:
            g=(abs(rr.y-rr.P104T)-abs(rr.y-rr[m])).to_numpy();l,h=ci(rr,g)
            out.append(dict(scope=s,model=m,n=len(rr),n_unique=rr.idx.nunique(),mae=abs(rr.y-rr[m]).mean(),gain=g.mean(),ci_lo=l,ci_hi=h))
    pd.DataFrame(out).to_csv(O/'P112_RESULTS.csv',index=False)
    print(audit.to_string(index=False));print(pd.DataFrame(out).query("scope=='pooled'").to_string(index=False),flush=True)
    # Matched-population diagnostics; no routing selection.
    r['fresh_better']=(abs(r.y-r.fresh_context)<abs(r.y-r.P104T))
    r['oracle_min']=np.minimum(abs(r.y-r.P104T),abs(r.y-r.fresh_context))
    seg=d.iloc[r.idx.to_numpy()].reset_index(drop=True)
    masks={'all':np.ones(len(r),bool),'price_firm':seg.price_firm.eq(1),'negotiable':seg.price_firm.eq(0),'missing_km':seg.km.isna(),'old_known':seg.reg_year.le(2007)&seg.km.notna(),'original_route':r.route_mask}
    ss=[]
    for name,m in masks.items():
        rr=r[m];g=abs(rr.y-rr.P104T)-abs(rr.y-rr.fresh_context)
        ss.append(dict(segment=name,n=len(rr),n_unique=rr.idx.nunique(),P104T=abs(rr.y-rr.P104T).mean(),fresh=abs(rr.y-rr.fresh_context).mean(),fresh_wins=rr.fresh_better.mean(),error_corr=np.corrcoef(rr.y-rr.P104T,rr.y-rr.fresh_context)[0,1],oracle=rr.oracle_min.mean(),oracle_gain=(abs(rr.y-rr.P104T)-rr.oracle_min).mean()))
    pd.DataFrame(ss).to_csv(O/'P112_SEGMENTS.csv',index=False)
    print(pd.DataFrame(ss).to_string(index=False),flush=True)
