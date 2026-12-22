"""P104 direct version-text residual modeling. No external text, identifiers,
or target-derived encoding. Rare trims borrow character/word token information;
sparse text-regime interactions and low rank text SVD complement raw features.
Reference anchor from approximate P103 alignment, with no-text control.
"""
import os,sys,time
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for p in ['p99_work','p100_work','p101_work','p102_work','p103_work']:sys.path.insert(0,str(ROOT/p))
from structural import *
from calibrate_hedonic import get_hed,compact
from anchorcal import base_cdf
from calibration import CUTS,GRID,median
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from scipy import sparse
def txt(d):
    # Only original trim text. Make & model are already in dense design.
    return d.version.fillna('__missing__').astype(str).str.lower().str.replace(r'([a-z])([0-9])',r'\1 \2',regex=True).str.replace(r'([0-9])([a-z])',r'\1 \2',regex=True)
def parsed(d):
    v=txt(d)
    arr=[]
    patterns=[r'(\d{2,3})\s*(?:bhp|hp|ps|cv|ch)\b',r'(\d{2,3})\s*kw\b',r'(?<!\d)(\d\.\d{1,2})(?!\d)',r'(\d)\s*d\b',r'(\d)\s*seat',r'(?:dci|tdi|hdi|tsi|cdti)\s*(\d{2,3})']
    for pat in patterns:arr.append(pd.to_numeric(v.str.extract(pat)[0],errors='coerce').to_numpy())
    vocab=['sport|gti|gtd|amg|m sport|s line|r sport|st line','lux|premium|executive|elite|titanium|platinum|prestige|exclusive','base|classic|access|entry','turbo|tdi|tsi|tce|cdti|dci|hdi','hybrid|electric|plug.in','4wd|awd|quattro|xdrive|4matic','dsg|auto|pdk|tiptronic|geartronic','leather|pan roof|sunroof','facelift|edition|limited','estate|touring|wagon','hatchback|saloon|coupe|cabriolet','nav|sat nav|navigation','blue|eco|energy|efficient','suv|cross|allroad']
    for p in vocab:arr.append(v.str.contains(p,regex=True).to_numpy(float))
    arr.extend([v.str.len(),v.str.count(r'\d'),v.str.count(r'\('),v.str.split().str.len()])
    return np.column_stack(arr)
def design(tr,q,C,D,M,Mq,H,Hq,F,Fq,G,Gq,A,B,pr,pq):
    E,Eq=compact(H,M),compact(Hq,Mq)
    r,s,ca,cb=raw_design(tr,q)
    # Matched base, explicit current anchor feature to reduce proxy mismatch.
    im=SimpleImputer(strategy='median',keep_empty_features=True,add_indicator=True)
    a=im.fit_transform(np.c_[C[:,:37],M,E,F,G,A,r,pr,np.log1p(pr)])
    b=im.transform(np.c_[D[:,:37],Mq,Eq,Fq,Gq,B,s,pq,np.log1p(pq)])
    sc=StandardScaler().fit(a);a=np.clip(sc.transform(a),-4,4);b=np.clip(sc.transform(b),-4,4)
    X=np.c_[np.ones(len(a)),a,ca*.75];V=np.c_[np.ones(len(b)),b,cb*.75]
    # Extract auxiliary text facts, including actual trim power and engine spec.
    im=SimpleImputer(strategy='median',keep_empty_features=True,add_indicator=True);z=im.fit_transform(parsed(tr));w=im.transform(parsed(q));sc=StandardScaler().fit(z)
    z=np.clip(sc.transform(z),-4,4);w=np.clip(sc.transform(w),-4,4)
    parts=[];partsq=[]
    for mode,ng,mx in [('char_wb',(2,5),12000),('word',(1,2),6000)]:
        t=TfidfVectorizer(analyzer=mode,ngram_range=ng,min_df=3,max_features=mx,sublinear_tf=True)
        parts.append(t.fit_transform(txt(tr)));partsq.append(t.transform(txt(q)))
    T=sparse.hstack(parts,format='csr');Tq=sparse.hstack(partsq,format='csr')
    sv=TruncatedSVD(n_components=32,random_state=104).fit(T)
    h=sv.transform(T);hq=sv.transform(Tq);ss=StandardScaler().fit(h)
    baseX=sparse.csr_matrix(X);baseV=sparse.csr_matrix(V)
    denseX=sparse.csr_matrix(np.c_[X,z*.6,np.clip(ss.transform(h),-4,4)*.6])
    denseV=sparse.csr_matrix(np.c_[V,w*.6,np.clip(ss.transform(hq),-4,4)*.6])
    # Token effects pooled over shared base, but each observable regime
    # receives small deviations. Sparse design remains lightweight.
    def add(t,d):
        f=d.price_firm.to_numpy(float);p=d.seller_type.eq('private').to_numpy(float);m=d.km.isna().to_numpy(float)
        age=np.clip((2019-d.reg_year.to_numpy(float)-9)/7,-2,2)
        return sparse.hstack([t*4,t.multiply((~f.astype(bool)&p.astype(bool))[:,None])*2,t.multiply(m[:,None])*2,
             t.multiply(f[:,None])*2,t.multiply(age[:,None])*1.5],format='csr')
    return {'control':(baseX,baseV),'parsed_svd':(denseX,denseV),
            'tokens':(sparse.hstack([denseX,T*4],format='csr'),sparse.hstack([denseV,Tq*4],format='csr')),
            'token_interactions':(sparse.hstack([denseX,add(T,tr)],format='csr'),sparse.hstack([denseV,add(Tq,q)],format='csr'))}
def lad(X,V,C,D,y,p,pq,lam,kind):
    s=np.maximum(1,1+p) if kind=='relative' else np.maximum(1.5,.5*(C[:,23]-C[:,17]))
    sq=np.maximum(1,1+pq) if kind=='relative' else np.maximum(1.5,.5*(D[:,23]-D[:,17]))
    Y=(y-p)/s;W=s/s.sum();pen=np.ones(X.shape[1]);pen[0]=.05
    def obj(w):
        r=X@w-Y;v=np.sqrt(r*r+.04**2)
        return W@v+lam*(pen@w**2),X.T@(W*r/v)+2*lam*pen*w
    w=minimize(obj,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':200,'ftol':1e-9}).x
    return np.maximum(0,pq+sq*(V@w))
def experts(tr,q,C,D,M,Mq,H,Hq,F,Fq,G,Gq,A,B,pr,pq):
    U=design(tr,q,C,D,M,Mq,H,Hq,F,Fq,G,Gq,A,B,pr,pq);y=tr.discount.to_numpy();out={}
    for k,(X,V) in U.items():
        for lam in [.06,.12]:
            out[f'{k}_relative_{lam}']=lad(X,V,C,D,y,pr,pq,lam,'relative')
        if k in ['control','tokens','token_interactions']:out[k+'_tail']=lad(X,V,C,D,y,pr,pq,.10,'tail')
    return out
def run(job):
    s,f=job;t=time.time();d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv]
    H,Hq=get_hed(s,f,it,iv);z=np.load(ROOT/f'p100_work/pressure_features_{s}_{f}.npz');assert np.array_equal(z['it'],it);F,Fq=z['F'],z['Fq']
    z=np.load(ROOT/f'p104_work/aligned_ref_{s}_{f}.npz');assert np.array_equal(z['it'],it);pr=z['p103']
    z=np.load(ROOT/f'p103_work/graph_features_{s}_{f}.npz');assert np.array_equal(z['it'],it);G,Gq=z['G'],z['Gq']
    z=np.load(ROOT/f'p102_work/fingerprint_features_{s}_{f}.npz');assert np.array_equal(z['it'],it);A,B=z['A'],z['B']
    ref=pd.read_csv(ROOT/f'deliverables/P103/oof_{s}.csv').set_index('idx').loc[iv];assert np.array_equal(ref.id,q.id)
    out=experts(tr,q,C,D,M,Mq,H,Hq,F,Fq,G,Gq,A,B,pr,ref.INDUCTIVE.to_numpy())
    res=pd.DataFrame(dict(idx=iv,fold=f,y=q.discount.to_numpy(),P103=ref.INDUCTIVE.to_numpy(),P103T=ref.TRANSDUCTIVE.to_numpy(),**out));res.to_csv(ROOT/f'p104_work/trim_{s}_{f}.csv',index=False)
    print(s,f,round(time.time()-t,1),'base',round(abs(res.y-res.P103).mean(),5),'best',sorted((float(abs(res.y-(.7*res.P103+.3*v)).mean()),k) for k,v in out.items())[:5],flush=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true');a=p.parse_args()
    jobs=[(s,f) for s in SEEDS for f in range(1,6)]
    jobs=[jobs[0],jobs[5]] if a.pilot else [j for j in jobs if not (ROOT/f'p104_work/trim_{j[0]}_{j[1]}.csv').exists()]
    with ProcessPoolExecutor(max_workers=3) as ex:list(ex.map(run,jobs))
