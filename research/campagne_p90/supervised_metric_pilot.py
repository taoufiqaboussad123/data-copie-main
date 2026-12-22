from __future__ import annotations
import json,time
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import RobustScaler

ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent; SEED=84471613
CONT=['log_price','age','log_km','km_missing']; CAT=['make','model','city','seller_type','fuel','gearbox','price_firm']; P=len(CONT)+len(CAT)
K=35; H=1.0; PAIRS=30000; B_CANDIDATES=13; L2=0.1

def raw(df):
 p=pd.to_numeric(df.price_mad,errors='coerce').to_numpy(float); year=pd.to_numeric(df.reg_year,errors='coerce').to_numpy(float); km=pd.to_numeric(df.km,errors='coerce').to_numpy(float); miss=~np.isfinite(km)
 return np.column_stack([np.log1p(np.maximum(p,0)/1000),(2026-year)/10,np.log1p(np.maximum(km,0)/10000),miss.astype(float)])

def prep_fit(ref, seed):
 a=raw(ref); med=np.nanmedian(a,axis=0);med=np.where(np.isfinite(med),med,0);a=np.where(np.isfinite(a),a,med)
 sc=RobustScaler(quantile_range=(25,75)).fit(a); z=np.clip(np.nan_to_num(sc.transform(a)), -20,20)
 rng=np.random.default_rng(seed); n=len(ref); ia=rng.integers(0,n,size=50000); ib=rng.integers(0,n,size=50000)
 same=ref.seller_id.fillna('__MISS__').astype(str).to_numpy()[ia]==ref.seller_id.fillna('__MISS__').astype(str).to_numpy()[ib]
 ok=(ia!=ib)&(~same); ia=ia[ok][:30000]; ib=ib[ok][:30000]
 if len(ia)<5000: raise RuntimeError('too few different-seller training pairs')
 scale=np.mean((z[ia]-z[ib])**2,axis=0);scale=np.where(scale>1e-8,scale,1.)
 cats=[]; catscale=[]
 for c in CAT:
  v=ref[c].astype('string').fillna('__MISS__').astype(str).to_numpy(); cats.append(v)
  q=np.mean(v[ia]!=v[ib]);catscale.append(q if q>1e-6 else 1.)
 return {'med':med,'scaler':sc,'zref':z,'pair_i':ia,'pair_j':ib,'scale':scale,'cats':cats,'catscale':np.asarray(catscale)}

def pair_components(ref, query, prep):
 a=raw(query);a=np.where(np.isfinite(a),a,prep['med']);zq=np.clip(np.nan_to_num(prep['scaler'].transform(a)),-20,20);zr=prep['zref']
 n,m=len(query),len(ref); out=np.empty((n,m,P),dtype=np.float32)
 for j in range(len(CONT)):
  out[:,:,j]=((zq[:,j,None]-zr[None,:,j])**2/prep['scale'][j]).astype(np.float32)
 for j,c in enumerate(CAT):
  q=query[c].astype('string').fillna('__MISS__').astype(str).to_numpy();r=ref[c].astype('string').fillna('__MISS__').astype(str).to_numpy()
  out[:,:,len(CONT)+j]=(q[:,None]!=r[None,:]).astype(np.float32)/prep['catscale'][j]
 return out

def fit_A(ref,yref,prep):
 ia=prep['pair_i'];ib=prep['pair_j'];zr=prep['zref'];X=np.empty((len(ia),P),dtype=float)
 for j in range(len(CONT)): X[:,j]=(zr[ia,j]-zr[ib,j])**2/prep['scale'][j]
 for j,c in enumerate(CAT): X[:,len(CONT)+j]=(prep['cats'][j][ia]!=prep['cats'][j][ib]).astype(float)/prep['catscale'][j]
 target=np.abs(np.asarray(yref)[ia]-np.asarray(yref)[ib]);target=target/max(target.mean(),1e-8)
 center=np.full(P,1/P)
 def fun(w):
  e=X@w-target
  return float(np.mean(e*e)+L2*np.mean((w-center)**2))
 def jac(w):
  e=X@w-target
  return 2*(X.T@e)/len(e)+2*L2*(w-center)/P
 res=minimize(fun,center,jac=jac,bounds=[(0.,1.)]*P,constraints=[{'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones_like(w)}],method='SLSQP',options={'maxiter':150,'ftol':1e-9})
 w=np.maximum(res.x,0);w=w/max(w.sum(),1e-12)
 return w,{'success':bool(res.success),'objective':float(res.fun),'iterations':int(res.nit)}

def local_pred(yref,comps,w,k=K,h=H, ref_seller=None,q_seller=None):
 D=np.sqrt(np.maximum(np.einsum('qmp,p->qm',comps,w,optimize=True),0))
 if ref_seller is not None:
  rs=np.asarray(ref_seller,str);qs=np.asarray(q_seller,str);D[qs[:,None]==rs[None,:]]=np.inf
 order=np.argsort(D,axis=1,kind='stable')[:,:k];dd=np.take_along_axis(D,order,axis=1)
 yy=np.asarray(yref)[order];band=np.maximum(dd[:,-1]*h,1e-8);ww=np.exp(-.5*(dd/band[:,None])**2);ww=np.where(np.isfinite(dd),ww,0);ww/=np.maximum(ww.sum(axis=1,keepdims=True),1e-12)
 ix=np.argsort(yy,axis=1,kind='stable');ys=np.take_along_axis(yy,ix,axis=1);ws=np.take_along_axis(ww,ix,axis=1);cum=ws.cumsum(axis=1);pos=(cum>=.5).argmax(axis=1);row=np.arange(len(ys));p=ys[row,pos]
 p0=(ww*(yy==0)).sum(axis=1);p03=(ww*(yy==.3)).sum(axis=1);eff=1/np.maximum((ww*ww).sum(axis=1),1e-12)
 return p,p0,p03,eff

def candidate_weights(seed):
 rng=np.random.default_rng(seed);u=np.full(P,1/P);out=[u]
 for _ in range(B_CANDIDATES-1):out.append(.8*u+.2*rng.dirichlet(np.full(P,1.5)))
 return out

def mae(y,p):return float(np.mean(np.abs(np.asarray(y)-np.asarray(p))))
def brier(y,p):return float(np.mean((np.asarray(y)-np.asarray(p))**2))

start=time.perf_counter();df=pd.read_csv(ROOT/'data/train.csv');y=df.discount.to_numpy(float)
oof={k:np.full(len(df),np.nan) for k in ['metric_A','metric_B']};meta={k:{a:np.full(len(df),np.nan) for a in ['p0','p03','effn']} for k in oof}
folds=[];weights=[]
for f in range(1,6):
 z=np.load(ROOT/f'research/campagne_p83_quater_reprise/fold_{SEED}_{f}.npz',allow_pickle=False);tr=z['train_idx'];va=z['idx'];groups=df.seller_id.iloc[tr].fillna('__MISS__').astype(str).to_numpy()
 # A: pairwise continuous-target metric fit only on the outer training sample; no external labels or tuning.
 prep=prep_fit(df.iloc[tr],90000+f);wa,info=fit_A(df.iloc[tr],y[tr],prep);comp=pair_components(df.iloc[tr],df.iloc[va],prep)
 pa,p0,p03,eff=local_pred(y[tr],comp,wa,ref_seller=df.seller_id.iloc[tr].fillna('__MISS__'),q_seller=df.seller_id.iloc[va].fillna('__MISS__'))
 oof['metric_A'][va]=pa;meta['metric_A']['p0'][va]=p0;meta['metric_A']['p03'][va]=p03;meta['metric_A']['effn'][va]=eff
 # B: direct internal-CV MAE choice over a strongly shrunk positive metric simplex; all folds group-split by seller.
 cv=GroupKFold(3);cands=candidate_weights(90100+f);scores=np.zeros(len(cands));nseen=0
 for ia,ib in cv.split(tr,y[tr],groups):
  ir=tr[ia];iv=tr[ib];pprep=prep_fit(df.iloc[ir],91000+f*10+len(ib));cc=pair_components(df.iloc[ir],df.iloc[iv],pprep);ys=y[ir]
  for j,w in enumerate(cands):
   pred,*_=local_pred(ys,cc,w,ref_seller=df.seller_id.iloc[ir].fillna('__MISS__'),q_seller=df.seller_id.iloc[iv].fillna('__MISS__'))
   scores[j]+=np.abs(y[iv]-pred).sum()
  nseen+=len(iv)
 score=scores/nseen;penalty=np.array([.05*np.sum((w-1/P)**2) for w in cands]);j=int(np.argmin(score+penalty));wb=cands[j]
 bprep=prep_fit(df.iloc[tr],92000+f);bc=pair_components(df.iloc[tr],df.iloc[va],bprep);pb,bp0,bp03,beff=local_pred(y[tr],bc,wb,ref_seller=df.seller_id.iloc[tr].fillna('__MISS__'),q_seller=df.seller_id.iloc[va].fillna('__MISS__'))
 oof['metric_B'][va]=pb;meta['metric_B']['p0'][va]=bp0;meta['metric_B']['p03'][va]=bp03;meta['metric_B']['effn'][va]=beff
 weights.append({'fold':f,'A_weights':dict(zip(CONT+CAT,map(float,wa))),'A_fit':info,'B_selected_candidate':j,'B_inner_mae':float(score[j]),'B_metric_weights':dict(zip(CONT+CAT,map(float,wb))),'B_all_inner_mae':score.tolist()})
 for model,pred,pzero,pzero3,effn in [('metric_A',pa,p0,p03,eff),('metric_B',pb,bp0,bp03,beff)]:
  folds.append({'fold':f,'model':model,'n':len(va),'MAE':mae(y[va],pred),'T4_MAE':mae(y[va],z['T4']),'gain_T4_minus_candidate':mae(y[va],z['T4'])-mae(y[va],pred),'brier_p0':brier(y[va]==0,pzero),'brier_p03':brier(y[va]==.3,pzero3),'mean_effN':float(np.mean(effn))})
 print('metric fold',f,'A',round(folds[-2]['MAE'],4),'B',round(folds[-1]['MAE'],4),flush=True)

out=df[['id','seller_id','discount']].copy().rename(columns={'discount':'y'});out['T4']=np.nan
for f in range(1,6):
 z=np.load(ROOT/f'research/campagne_p83_quater_reprise/fold_{SEED}_{f}.npz',allow_pickle=False);out.loc[z['idx'],'T4']=z['T4']
for model,pred in oof.items():
 out['pred_'+model]=pred
 for m,v in meta[model].items():out[f'{m}_{model}']=v
out.to_csv(OUT/'supervised_metric_oof.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(folds).to_csv(OUT/'supervised_metric_fold_results.csv',index=False,encoding='utf-8-sig')
(OUT/'supervised_metric_weights.json').write_text(json.dumps({'features':CONT+CAT,'folds':weights,'seconds':time.perf_counter()-start,'note':'post-diagnostic exploratory; all pair targets and CV labels are within outer train; external labels are not used.'},indent=2,ensure_ascii=False),encoding='utf-8')
# Pooled aggregate and paired seller bootstrap.
rng=np.random.default_rng(93000);unique,inv=np.unique(out.seller_id.fillna('__MISS__').astype(str),return_inverse=True);B=3000;rows=[]
for model,pred in oof.items():
 gain=np.abs(y-out.T4.to_numpy())-np.abs(y-pred);sums=np.bincount(inv,weights=gain);counts=np.bincount(inv);boots=[]
 for st in range(0,B,200):
  draw=rng.integers(0,len(unique),size=(min(200,B-st),len(unique)));boots.extend((sums[draw].sum(axis=1)/counts[draw].sum(axis=1)).tolist())
 rows.append({'model':model,'MAE':mae(y,pred),'T4_MAE':mae(y,out.T4),'gain':float(gain.mean()),'CI_low':float(np.quantile(boots,.025)),'CI_high':float(np.quantile(boots,.975)),'folds_won':int(sum(r['gain_T4_minus_candidate']>0 for r in folds if r['model']==model)),'residual_corr_T4':float(np.corrcoef(y-out.T4,y-pred)[0,1])})
pd.DataFrame(rows).to_csv(OUT/'supervised_metric_summary.csv',index=False,encoding='utf-8-sig')
print(pd.DataFrame(rows).to_string(index=False))
