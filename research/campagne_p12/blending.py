"""P12. Évaluation de prédictions OOF figées, sans apprentissage."""
from pathlib import Path
import hashlib,json,os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
D=Path(__file__).resolve().parent
root=D.parents[1]
src=[root/'data/train.csv',D.parent/'campagne_p9/lambda12_oof_predictions.npz',
     D.parent/'campagne_p10/rank2_full_oof_predictions.npz']
sub=[root/'submissions'/x for x in ['submission5_decote_net_20261213.csv','submission_p10_rank2_decote_net_20261214.csv']]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
before={p.relative_to(root).as_posix():sha(p) for p in src+sub}
assert sha(src[0])=='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
assert [sha(p) for p in sub]==['eb1240c1773aa6be554380bf872b6bad19db96cfab9d8fba3d8577303c2bbd92','32e1ee2614d0f2c62dc5aede367390effe5f7ce921f644812cce64a837d5d462']
parity=json.loads((src[2].parent/'baseline_parity_p9.json').read_text())
assert parity['all_parity_checks_passed'] and len(parity['folds'])==5
t=pd.read_csv(src[0]); y=t.discount.to_numpy(); n=len(t)
assert n==5000 and t.id.is_unique
fold=np.zeros(n,int);count=fold.copy()
cell=t.make+'|'+t.model+'|'+t.reg_year.astype(str)
for j,(i,v) in enumerate(KFold(5,shuffle=True,random_state=947123).split(t),1):
    fold[v]=j
    count[v]=cell.iloc[v].map(cell.iloc[i].value_counts()).fillna(0).astype(int)
def read(path,k):
    with np.load(path,allow_pickle=False) as z:
        idx=z['idx']
        assert np.array_equal(np.sort(idx),np.arange(n))
        assert np.array_equal(z['fold'],fold[idx])
        return z[k][np.argsort(idx)]
a=read(src[1],'lambda1'); b=read(src[2],'rank2')
flex=t.price_firm.eq(0).to_numpy(); pro=t.seller_type.eq('dealer').to_numpy()
miss=t.km.isna().to_numpy();old=t.reg_year.le(2011).to_numpy()
assert np.isfinite([a,b,y]).all() and (a[~flex]==0).all() and (b[~flex]==0).all()
weights=np.array([1.,.75,.5,.25,0.])
names=['S5','75_25','50_50','25_75','S6']
pred=a[:,None]*weights+b[:,None]*(1-weights)
loss=abs(y[:,None]-pred)
assert np.allclose(loss.mean(0)[[0,4]],[3.1893656567376376,3.1786906747003782],rtol=0,atol=1e-10)
# Sélection dans la grille demandée, grille avec extrêmes et minimum continu par médiane pondérée.
def optimum(m):
    q=m&(a!=b)
    ratios=(y[q]-b[q])/(a[q]-b[q])
    ix=np.argsort(ratios)
    c=np.abs(a[q]-b[q])[ix].cumsum()
    return float(np.clip(ratios[ix[np.searchsorted(c,c[-1]/2)]],0,1))
allrows=np.ones(n,bool)
cv=np.zeros((n,3));choices=[]
for j in range(1,6):
    hold=fold==j
    scores=loss[~hold].mean(0)
    for l,w in enumerate([weights[1+np.argmin(scores[1:4])],weights[scores.argmin()],optimum(~hold)]):
        cv[hold,l]=w*a[hold]+(1-w)*b[hold]
        choices.append(dict(pli=j,choix=['trois','cinq','continu'][l],poids_S5=w,
            mae_selection=np.abs(y[~hold]-w*a[~hold]-(1-w)*b[~hold]).mean(),
            mae_evaluation=abs(y[hold]-cv[hold,l]).mean()))
names+=['CV3','CV5','CV_continu']
L=np.column_stack([loss,abs(y[:,None]-cv)])
e=y-a;f=y-b
masks={'total':allrows,'ferme':~flex,'negociable':flex,'neg_pro':flex&pro,'neg_part':flex&~pro,
       'neg_km_abs':flex&miss,'neg_km_obs':flex&~miss,'neg_ancien_abs':flex&old&miss,
       'neg_ancien_obs':flex&old&~miss,'neg_recent_abs':flex&~old&miss,'neg_recent_obs':flex&~old&~miss,
       'cellule_absente':count==0,'cellule_1_4':(count>=1)&(count<5),'cellule_5plus':count>=5,
       'remise_15plus':y>=15,'neg_15plus':flex&(y>=15),'neg_sous15':flex&(y<15),
       'ferme_15plus':~flex&(y>=15),'neg_zero':flex&(y==0),'neg_03':flex&(y==.3)}
B=5000
def bootstrap(m):
    # Chaque tirage conserve toutes les lignes du vendeur, avec leur multiplicité.
    code=pd.factorize(t.seller_id[m])[0]
    sums=np.column_stack([np.bincount(code)]+[np.bincount(code,weights=x) for x in L[m].T])
    rng=np.random.default_rng(120026)
    out=np.empty((B,L.shape[1]))
    for i in range(0,B,100):
        agg=sums[rng.integers(len(sums),size=(100,len(sums)))].sum(axis=1)
        out[i:i+100]=agg[:,1:]/agg[:,:1]
    return out
def corr(x,z):
    return np.corrcoef(x,z)[0,1] if x.std()>0 and z.std()>0 else np.nan
def ratios(m):
    u,v=e[m],f[m]; lo=np.minimum(a[m],b[m]);hi=np.maximum(a[m],b[m])
    best=np.abs(y[m]-np.clip(y[m],lo,hi))
    return dict(corr_res=corr(u,v),corr_pertes=corr(abs(u),abs(v)),corr_pred=corr(a[m],b[m]),
                oppose=(u*v<0).mean(),meme_signe_strict=(u*v>0).mean(),au_moins_un_exact=(u*v==0).mean(),
                sous_deux=((u>0)&(v>0)).mean(),mediane_y=np.median(y[m]),mediane_s5=np.median(a[m]),mediane_s6=np.median(b[m]),
                ecart_moyen=abs(a[m]-b[m]).mean(),oracle_choix=np.minimum(abs(u),abs(v)).mean(),
                oracle_convexe=best.mean(),contribution_oracle=best.sum()/n,
                gain_convexite_50=(.5*(abs(u)+abs(v))-abs((u+v)/2)).mean())
rows=[];comp=[];folds=[]
for name,m in masks.items():
    means=L[m].mean(0)
    boot=bootstrap(m)
    comp.append(dict(segment=name,n=m.sum(),**ratios(m)))
    for k,label in enumerate(names):
        row=dict(segment=name,n=m.sum(),modele=label,mae=means[k])
        for key,arr in [('mae',boot[:,k]),('gain_S5',boot[:,0]-boot[:,k]),('gain_S6',boot[:,4]-boot[:,k])]:
            if key!='mae':row[key]=means[0 if key=='gain_S5' else 4]-means[k]
            row[key+'_bas'],row[key+'_haut']=np.quantile(arr,[.025,.975])
        rows.append(row)
    for j in range(1,6):
        h=m&(fold==j)
        if h.any(): folds.append(dict(segment=name,pli=j,n=h.sum(),**dict(zip(names,L[h].mean(0)))))
    if name=='total':
        freq=np.bincount(boot[:,:5].argmin(1),minlength=5)/B
        # Intervalles simultanés sur les six différences planifiées, via maximum des écarts centrés.
        diffs=np.hstack([boot[:,[k]]-boot[:,1:4] for k in (0,4)])
        obs=np.r_[means[0]-means[1:4],means[4]-means[1:4]]
        margin=np.quantile(np.max(abs(diffs-obs),axis=1),.95)
w=optimum(allrows)
summary=dict(entrees=before,seed=947123,tirages=B,seed_bootstrap=120026,
             optimum_descriptif_S5=w,mae_optimum=abs(y-w*a-(1-w)*b).mean(),
             frequences_minimum_grille=dict(zip(names[:5],freq)),marge_simultanee_95=margin)
assert before=={p.relative_to(root).as_posix():sha(p) for p in src+sub}
for file,values in [('scores',rows),('complementarite',comp),('plis',folds),('validation_poids',choices)]:
    pd.DataFrame(values).to_csv(D/(file+'.csv'),index=False,float_format='%.10f')
(D/'audit.json').write_text(json.dumps(summary,indent=2))
print(pd.DataFrame(rows[:8]).round(6).to_string(index=False))
print(pd.DataFrame(folds[:5]).round(6).to_string(index=False))
print(summary)
