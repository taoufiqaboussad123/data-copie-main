"""P36 H1 — médiane pénalisée, sans données externes."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from research.campagne_01 import validation as val
from research.campagne_p20 import run_p20a as pa

def economic(tr,query,fold):
    q=query.copy()
    q['discount']=np.nan
    seed=220319+100*fold
    x,v=val.features(tr,q,'deux',seed,False,False)
    (a,b,_),(aq,bq,_),err=pa.ridge_components(tr,q,seed+37,5)
    assert err<1e-3
    return (a,b,x.market_log_price_gap_oof.to_numpy()), (aq,bq,v.market_log_price_gap_oof.to_numpy())

class Design:
    def raw(self,d,eco,fit=False):
        d=val.normalized(d,'deux')
        A,B,D=eco
        opts=[c for c in d if c.startswith('opt_')]
        num=pd.DataFrame(dict(year=d.reg_year, logprice=np.log(d.price_mad),
            logkm=np.log1p(d.km.clip(lower=0)), logengine=np.log(d.engine_l),
            fiscal=d.fiscal_power, photos=d.n_photos, ads=np.log1p(d.seller_n_ads.clip(lower=0)),
            tenure=d.seller_since_months, desc=np.log1p(d.desc_length.clip(lower=0)),
            options=d[opts].fillna(0).sum(axis=1), A=A,B=B,D=D)).reset_index(drop=True)
        cats=['seller_type','city','service_history','origin','first_owner','fuel','gearbox','body_type','make']
        if fit:
            self.medians=num.median().fillna(0)
            self.knots={c:np.unique(num[c].dropna().quantile([.25,.5,.75]).to_numpy())
                        for c in ('year','logkm','A','D')}
            self.levels={}
            for c in cats:
                counts=d[c].fillna('__NA__').astype(str).value_counts()
                self.levels[c]=set(counts[counts>=20].index)
        missing=num.isna().astype(float)
        missing=missing.loc[:,missing.any()] if fit else missing
        # Always use the training column list, including columns constant in a query.
        if fit:
            self.missing_cols=list(missing.columns)
        missing=num[self.missing_cols].isna().astype(float).add_prefix('missing_')
        filled=num.fillna(self.medians)
        parts=[filled,missing]
        for c in cats:
            s=d[c].fillna('__NA__').astype(str).reset_index(drop=True)
            s=s.where(s.isin(self.levels[c]),'__RARE__')
            for level in sorted(self.levels[c]|{'__RARE__'}):
                parts.append(pd.DataFrame({c+'='+level:(s==level).astype(float)}))
        curves={}
        for c,knots in self.knots.items():
            for j,k in enumerate(knots):
                name=c+'_hinge'+str(j)
                h=np.maximum(filled[c].to_numpy()-k,0)
                parts.append(pd.DataFrame({name:h}))
                if c in ('A','D'): curves[name]=h
        curves.update(A=filled.A.to_numpy(),D=filled.D.to_numpy())
        X=pd.concat(parts,axis=1)
        M=d.km.isna().to_numpy(float)
        pro=d.seller_type.eq('dealer').to_numpy(float)
        non=d.service_history.eq('non').to_numpy(float)
        absent=d.service_history.isna().to_numpy(float)
        W={}
        for c,z in curves.items():
            for label,v in [('M',M),('pro',pro),('non',non),('absent',absent)]:
                W[c+'*'+label]=z*v
        W.update(M_pro=M*pro,M_year=M*filled.year.to_numpy(),M_B=M*filled.B.to_numpy())
        return X,pd.DataFrame(W)

    def fit(self,d,eco):
        x,w=self.raw(d,eco,True)
        self.xcols=list(x.columns); self.wcols=list(w.columns)
        self.xmean=x.mean(); self.xstd=x.std(ddof=0)
        self.wmean=w.mean(); self.wstd=w.std(ddof=0)
        self.xkeep=self.xstd>1e-12; self.wkeep=self.wstd>1e-12
        return self.transform_raw(x,w)
    def transform_raw(self,x,w):
        x=((x[self.xcols]-self.xmean)/self.xstd.where(self.xkeep)).loc[:,self.xkeep]
        w=((w[self.wcols]-self.wmean)/self.wstd.where(self.wkeep)).loc[:,self.wkeep]
        return x.to_numpy(float),w.to_numpy(float),list(x.columns),list(w.columns)
    def transform(self,d,eco):
        return self.transform_raw(*self.raw(d,eco))

def project(v):
    # Projection euclidienne sur [-1,1]^n et somme nulle.
    lo=float(v.min()-1); hi=float(v.max()+1)
    t=float(np.median(v))
    for _ in range(60):
        z=np.clip(v-t,-1.,1.)
        s=z.sum()
        if abs(s)<1e-10: return z
        if s>0: lo=t
        else: hi=t
        free=np.count_nonzero((z>-1)&(z<1))
        candidate=t+s/free if free else (lo+hi)/2
        t=candidate if lo<candidate<hi else (lo+hi)/2
    return np.clip(v-t,-1.,1.)

def solve(X,W,y,mode,deadline):
    import time
    if mode=='base':
        W=np.empty((len(y),0))
    n=len(y)
    H=np.column_stack([X/np.sqrt(.01),W/np.sqrt(.10)])
    L=float(np.linalg.eigvalsh(H.T@H)[-1]/n)
    v=np.zeros(n); z=v.copy(); t=1.
    best=None
    for it in range(1,50001):
        if it%100==0 and time.perf_counter()>deadline: raise TimeoutError('budget solver')
        bx=X.T@z/(n*.01)
        bw=W.T@z/(n*.10)
        new=project(z+(y-X@bx-W@bw)/L)
        nt=(1+np.sqrt(1+4*t*t))/2
        if np.dot(z-new,new-v)>0:
            nz=new.copy(); nt=1.
        else: nz=new+(t-1)/nt*(new-v)
        v,z,t=new,nz,nt
        if it%25==0 or it==50000:
            b=X.T@v/(n*.01); g=W.T@v/(n*.10)
            penalty=.005*(b@b)+.05*(g@g)
            c=float(np.median(y-X@b-W@g))
            primal=float(np.mean(abs(y-c-X@b-W@g))+penalty)
            dual=float(v@y/n-penalty)
            gap=primal-dual
            best=(c,b,g,dict(iterations=it,gap=gap,primal=primal,dual=dual,L=L))
            if gap<=1e-4 and gap>=-1e-8: return best
    raise RuntimeError(f'Non-convergence après 50000 itérations: {best[3]}')

def fit_predict(tr,q,eco_tr,eco_q,mode,deadline):
    # H1 est appris uniquement sur les annonces négociables du train externe.
    flex=tr.price_firm.eq(0).to_numpy()
    tr=tr.iloc[np.flatnonzero(flex)].copy()
    eco_tr=tuple(v[flex] for v in eco_tr)
    design=Design()
    x,w,xnames,wnames=design.fit(tr,eco_tr)
    xx,ww,_,_=design.transform(q,eco_q)
    if mode=='noM':
        keep=np.array([not (s.endswith('*M') or s.startswith('M_')) for s in wnames])
        w=w[:,keep]; ww=ww[:,keep]
    c,b,g,info=solve(x,w,tr.discount.to_numpy(float),mode,deadline)
    p=np.clip(c+xx@b+(ww@g if len(g) else 0.),0,100)
    # Effets partiels A et D sur une grille, autres contributions centrées à zéro.
    info.update(n_x=len(b),n_w=len(g),coef_x=dict(zip(xnames,b)),
                coef_w=dict(zip([s for s in wnames if mode!='noM' or
                       not(s.endswith('*M') or s.startswith('M_'))],g)) if mode!='base' else {},
                intercept=c, xmean=design.xmean.to_dict(),xstd=design.xstd.to_dict(),
                wmean=design.wmean.to_dict(),wstd=design.wstd.to_dict(),knots={k:v.tolist() for k,v in design.knots.items()})
    return p,info
