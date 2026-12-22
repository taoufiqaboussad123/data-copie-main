"""P104: reference proxy alignment experiment.
Build cross-fitted P103-like reference predictions, applying P103 graph
specialists and two P102 corrections to the P100 reference proxy.
Not exact historical P103 nesting: inherited supervised C/M features can contain
other inner labels; no outer query discount enters. Explicit ablation keeps
features and algorithm fixed and changes only reference anchor.
"""
import os,sys,time
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for p in ['p99_work','p100_work','p101_work','p102_work','p103_work']:sys.path.insert(0,str(ROOT/p))
from structural import *
from calibrate_hedonic import get_hed,compact
from residual import smooth_lad
from anchorcal import offset_fit
from graph_varying import design,fit
from nested_router import features,censored,med
from hierarchical import fit as hier_fit
from sklearn.decomposition import PCA
def flags(d):
    f=d.price_firm.eq(1).to_numpy();p=d.seller_type.eq('private').to_numpy();m=d.km.isna().to_numpy()
    return f,~f&~p,~f&p&~m,~f&p&m
def proxy(tr,C,M,H,F,G,pr,A):
    y=tr.discount.to_numpy();E=compact(H,M);X=np.c_[C[:,:37],M,E,F,G];Xf=np.c_[C[:,:37],M,E,F,A]
    out=np.zeros(len(tr));baseplus=np.zeros(len(tr));seen=np.zeros(len(tr),bool)
    for a,b in GroupKFold(4).split(tr,groups=tr.seller_id):
        ta,tb=tr.iloc[a],tr.iloc[b];assert not set(ta.seller_id)&set(tb.seller_id)
        f,dealer,private,missing=flags(tb)
        # approximate P102 PLUS only two readily recomputed components.
        hi=hier_fit(ta.reset_index(drop=True),tb.reset_index(drop=True),C[a],C[b],pr[a],pr[b])['lad_0.004']
        fp=smooth_lad(Xf[a],y[a],pr[a],Xf[b],pr[b],'relative',.10,1.)
        pp=np.maximum(0,pr[b]+.1*private*(hi-pr[b])+.1*private*(fp-pr[b]));baseplus[b]=pp
        u,v=design(ta,tb,C[a],C[b],M[a],M[b],E[a],E[b],F[a],F[b],G[a],G[b],True)
        dealerpred=fit(ta,tb,C[a],C[b],pr[a],pr[b],u,v,'relative',.06,1.,False)
        privpred=smooth_lad(X[a],y[a],pr[a],X[b],pr[b],'relative',.10,1.)
        # strict raw model on inner train / query; graph functions exclude sellers
        u,v,*_=features(ta,tb)
        firmpred=med(censored(u,v,y[a],'raw',np.ones(len(a))))
        out[b]=pp+.3*(f*(firmpred-pp)+dealer*(dealerpred-pp)+private*(privpred-pp));seen[b]=True
    assert seen.all()
    return np.maximum(0,out),baseplus
def experts(tr,q,C,D,M,Mq,H,Hq,F,Fq,G,Gq,A,B,pr,pq,pt,anchor):
    E,Eq=compact(H,M),compact(Hq,Mq);y=tr.discount.to_numpy()
    X=np.c_[C[:,:37],M,E,F,G,A];V=np.c_[D[:,:37],Mq,Eq,Fq,Gq,B]
    out={}
    for name,base in [('old_proxy',pr),('aligned_proxy',anchor)]:
        for kind in ['relative','tail']:
            out[name+'_lad_'+kind]=smooth_lad(X,y,base,V,pq,kind,.10,1.)
        out[name+'_cdf']=offset_fit(X,V,C,D,y,base,pq,'atom',.06,True)
        out[name+'_cdf_compact']=offset_fit(np.c_[C[:,:37],M,E,F],np.c_[D[:,:37],Mq,Eq,Fq],C,D,y,base,pq,'atom',.06,True)
    # Different target anchor for transductive comparison, all new features
    # inductive; P103T itself carries transductive historical decisions.
    for kind in ['relative','tail']:
        out['aligned_T_'+kind]=smooth_lad(X,y,anchor,V,pt,kind,.10,1.)
    return out
def run(job):
    import json
    s,f=job;t=time.time();d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv]
    H,Hq=get_hed(s,f,it,iv);z=np.load(ROOT/f'p100_work/pressure_features_{s}_{f}.npz');assert np.array_equal(z['it'],it);F,Fq=z['F'],z['Fq']
    z=np.load(ROOT/f'p101_work/anchorcal_ref_{s}_{f}.npz');assert np.array_equal(z['it'],it);pr=z['p100']
    z=np.load(ROOT/f'p103_work/graph_features_{s}_{f}.npz');assert np.array_equal(z['it'],it);G,Gq=z['G'],z['Gq']
    z=np.load(ROOT/f'p102_work/fingerprint_features_{s}_{f}.npz');assert np.array_equal(z['it'],it);A,B=z['A'],z['B']
    ref=pd.read_csv(ROOT/f'deliverables/P103/oof_{s}.csv').set_index('idx').loc[iv];assert np.array_equal(ref.id,q.id)
    anchor,plus=proxy(tr,C,M,H,F,G,pr,A)
    np.savez_compressed(ROOT/f'p104_work/aligned_ref_{s}_{f}.npz',it=it,iv=iv,p100=pr,p103=anchor,p102=plus)
    diag=dict(p100_mae=float(abs(tr.discount-pr).mean()),p103_proxy_mae=float(abs(tr.discount-anchor).mean()),p102_proxy_mae=float(abs(tr.discount-plus).mean()))
    out=experts(tr,q,C,D,M,Mq,H,Hq,F,Fq,G,Gq,A,B,pr,ref.INDUCTIVE.to_numpy(),ref.TRANSDUCTIVE.to_numpy(),anchor)
    res=pd.DataFrame(dict(idx=iv,fold=f,y=q.discount.to_numpy(),P103=ref.INDUCTIVE.to_numpy(),P103T=ref.TRANSDUCTIVE.to_numpy(),**out));res.to_csv(ROOT/f'p104_work/anchor_{s}_{f}.csv',index=False)
    (ROOT/f'p104_work/anchor_{s}_{f}.json').write_text(json.dumps(diag,indent=2))
    print(s,f,round(time.time()-t,1),diag,'base',round(abs(res.y-res.P103).mean(),5),'best',sorted((float(abs(res.y-(.7*res.P103+.3*v)).mean()),k) for k,v in out.items() if 'aligned_T_' not in k)[:5],flush=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true');a=p.parse_args()
    jobs=[(s,f) for s in SEEDS for f in range(1,6)]
    jobs=[jobs[0],jobs[5]] if a.pilot else [j for j in jobs if not (ROOT/f'p104_work/anchor_{j[0]}_{j[1]}.csv').exists()]
    with ProcessPoolExecutor(max_workers=3) as ex:list(ex.map(run,jobs))
