from pathlib import Path
import numpy as np,pandas as pd,json
root=Path(__file__).resolve().parents[2]; out=Path(__file__).resolve().parent
train=pd.read_csv(root/'data/train.csv'); pred=pd.read_csv(out/'adaptive_median_oof.csv')
models=['original_mixed','original_mixed_knn35','economic','economic_knn35','categorical','categorical_knn35','random']
y=pred.y.to_numpy(); t4=pred.T4.to_numpy(); seller=pred.seller_id.fillna('__MISSING__').astype(str).to_numpy(); uniq,inv=np.unique(seller,return_inverse=True); rng=np.random.default_rng(90900); B=3000
# fixed population definitions; thresholds use only feature distributions.
segments={'all':np.ones(len(train),bool),'negotiable':train.price_firm.eq(0).to_numpy(),'old':train.reg_year.le(2011).to_numpy(),'km_missing':train.km.isna().to_numpy(),'private':train.seller_type.eq('private').to_numpy(),'low_price':train.price_mad.le(train.price_mad.quantile(.25)).to_numpy(),'old_negotiable_no_km':(train.reg_year.le(2011)&train.price_firm.eq(0)&train.km.isna()).to_numpy()}
rows=[]; boot_rows=[]; density=[]; calibration=[]
# cluster bootstrap sample indices once in chunks for reproducibility and memory.
for model in models:
 p=pred['pred_'+model].to_numpy(); dbase=np.abs(y-t4); dcand=np.abs(y-p); gain=dbase-dcand
 sums=np.bincount(inv,weights=gain); counts=np.bincount(inv)
 drawmeans=[]
 for start in range(0,B,200):
  draw=rng.integers(0,len(uniq),size=(min(200,B-start),len(uniq)))
  drawmeans.extend((sums[draw].sum(axis=1)/counts[draw].sum(axis=1)).tolist())
 ci=np.quantile(drawmeans,[.025,.975])
 b0=float(np.mean((pred['p0_'+model].to_numpy()-(y==0))**2)); b03=float(np.mean((pred['p03_'+model].to_numpy()-(y==.3))**2))
 calibration.append({'model':model,'observed_p0':float(np.mean(y==0)),'predicted_p0':float(pred['p0_'+model].mean()),'brier_p0':b0,'observed_p03':float(np.mean(y==.3)),'predicted_p03':float(pred['p03_'+model].mean()),'brier_p03':b03,'mean_iqr_neighbors':float(pred['iqr_'+model].mean()),'mean_effective_n':float(pred['effn_'+model].mean())})
 rows.append({'seed':84471613,'model':model,'n':len(y),'MAE':float(dcand.mean()),'T4_MAE':float(dbase.mean()),'gain_T4_minus_candidate':float(gain.mean()),'gain_bootstrap_seller_ci_low':float(ci[0]),'gain_bootstrap_seller_ci_high':float(ci[1]),'folds_won':int((pd.read_csv(out/'adaptive_median_fold_results.csv').query('space==@model').gain_T4_minus_candidate>0).sum()),'residual_correlation_T4':float(np.corrcoef(y-t4,y-p)[0,1])})
 for name,m in segments.items():
  m=np.asarray(m,bool); rows1={'seed':84471613,'fold':'OOF','segment_feature':'preset','segment':name,'n':int(m.sum()),'mae_candidate':float(dcand[m].mean()),'mae_T4':float(dbase[m].mean()),'gain_T4_minus_candidate':float(gain[m].mean()),'abs_error_share_T4':float(dbase[m].sum()/dbase.sum()),'model':model}
  boot_rows.append(rows1)
 eff=pred['effn_'+model].to_numpy(); bins=pd.qcut(pd.Series(eff).rank(method='first'),4,labels=['D1_low_effN','D2','D3','D4_high_effN'])
 for bn in ['D1_low_effN','D2','D3','D4_high_effN']:
  m=np.asarray(bins==bn); density.append({'model':model,'density_quartile':bn,'n':int(m.sum()),'mean_effN':float(eff[m].mean()),'MAE':float(dcand[m].mean()),'T4_MAE':float(dbase[m].mean()),'gain_T4_minus_candidate':float(gain[m].mean())})
summary=pd.DataFrame(rows); summary.to_csv(out/'adaptive_median_cluster_summary.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(boot_rows).to_csv(out/'adaptive_median_segment_summary.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(density).to_csv(out/'adaptive_median_density_summary.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(calibration).to_csv(out/'adaptive_median_calibration.csv',index=False,encoding='utf-8-sig')
print(summary.to_string(index=False));print('\nsegments selected:');print(pd.DataFrame(boot_rows).query("model in ['original_mixed','categorical','economic'] and segment in ['negotiable','old','km_missing','private','low_price','old_negotiable_no_km']").to_string(index=False));print('\ncalibration');print(pd.DataFrame(calibration).query("model in ['original_mixed','categorical','economic','random']").to_string(index=False))
