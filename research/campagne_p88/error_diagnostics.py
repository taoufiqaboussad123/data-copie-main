"""Descriptive, target-aware error contributions for P83 OOF outputs."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from scipy.stats import spearmanr
R=Path(__file__).resolve().parents[2]; O=Path(__file__).resolve().parent
train=pd.read_csv(R/'data/train.csv'); y=train.discount.to_numpy(float)
# fixed train-defined price groups; groups use only features, never target.
p=train.price_mad.to_numpy(float); q=np.nanquantile(p,[.25,.5,.75]); pricebin=pd.cut(p,[-np.inf,*q,np.inf],labels=['Q1','Q2','Q3','Q4'],include_lowest=True).astype(str)
report={}
for seed in (84471613,84471614):
 d=pd.read_csv(O/f'oof_matrix_p83_{seed}.csv'); s=d.pred__S11.to_numpy(float); t=d.pred__T3.to_numpy(float); b=d.pred__T4.to_numpy(float)
 residual=y-b; ae=np.abs(residual); oracle_loss=np.minimum.reduce([np.abs(y-s),np.abs(y-t),np.abs(y-b)])
 masks={
  'all':np.ones(len(y),bool),'firm':train.price_firm.eq(1).to_numpy(),'negotiable':train.price_firm.ne(1).to_numpy(),
  'km_missing':train.km.isna().to_numpy(),'km_present':train.km.notna().to_numpy(),
  'old_le_2011':train.reg_year.le(2011).to_numpy(),'recent_gt_2011':train.reg_year.gt(2011).to_numpy(),
  'old_negotiable_km_missing':(train.reg_year.le(2011)&train.price_firm.ne(1)&train.km.isna()).to_numpy(),
 }
 for v in ['dealer','private']:
  masks['seller_'+v]=train.seller_type.eq(v).to_numpy()
 for v in ['Q1','Q2','Q3','Q4']:
  masks['price_'+v]=pricebin.to_numpy()==v
 for v in train.city.value_counts().head(8).index:
  masks['city_'+str(v)]=train.city.eq(v).to_numpy()
 for v in train.make.value_counts().head(8).index:
  masks['make_'+str(v)]=train.make.eq(v).to_numpy()
 rows=[]
 for name,m in masks.items():
  if not m.any(): continue
  rows.append({'segment':name,'n':int(m.sum()),'mae_T4':float(ae[m].mean()),'mae_S11':float(np.abs(y[m]-s[m]).mean()),'mae_T3':float(np.abs(y[m]-t[m]).mean()),'gain_T4_vs_S11':float((np.abs(y[m]-s[m])-ae[m]).mean()),'abs_error_sum_T4':float(ae[m].sum()),'share_total_abs_error_T4':float(ae[m].sum()/ae.sum()),'mean_signed_residual_y_minus_T4':float(residual[m].mean()),'median_signed_residual':float(np.median(residual[m]))})
 out=pd.DataFrame(rows).sort_values('abs_error_sum_T4',ascending=False)
 out.to_csv(O/f'error_segments_p83_{seed}.csv',index=False)
 delta_t4_best=ae-oracle_loss
 def corr(a,b,method='spearman'):
  return float(spearmanr(a,b).statistic) if np.std(a)>0 and np.std(b)>0 else None
 report[str(seed)]={'T4_mae':float(ae.mean()),'total_abs_error':float(ae.sum()),'mean_abs_disagreement_S11_T3':float(np.abs(s-t).mean()),'spearman_abs_disagreement_with_T4_absolute_error':corr(np.abs(s-t),ae),'spearman_abs_disagreement_with_rowwise_oracle_gain':corr(np.abs(s-t),delta_t4_best),'rowwise_oracle_gain_mean':float(delta_t4_best.mean()),'share_rows_where_S11_beats_T4':float((np.abs(y-s)<ae).mean()),'share_rows_where_T3_beats_T4':float((np.abs(y-t)<ae).mean()),'top_contributors':out.head(12).to_dict(orient='records'),'segments_csv':f'error_segments_p83_{seed}.csv'}
(O/'error_diagnostics.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps({s:{k:v for k,v in x.items() if k not in ('top_contributors',)}|{'top_contributors':[(r['segment'],r['n'],round(r['share_total_abs_error_T4'],4),round(r['mae_T4'],4)) for r in x['top_contributors'][:10]]} for s,x in report.items()},indent=2,ensure_ascii=False))
