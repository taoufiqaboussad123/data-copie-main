from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1];O=R/'deliverables/P146'
d=pd.read_csv(R/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
o=pd.concat([pd.read_csv(R/f'deliverables/P104/oof_P104_{s}.csv').assign(seed=s) for s in [84471613,84471614]],ignore_index=True);q=d.iloc[o.idx.to_numpy()];assert np.array_equal(q.id,o.id) and np.allclose(q.discount,o.y)
y=o.y.to_numpy();p=o.P103T_P104.to_numpy();lo=np.minimum(y,p);hi=np.maximum(y,p)
edges=[0.,.3,2.,5.,10.,15.,20.,30.,max(45.,hi.max())];A=np.column_stack([np.maximum(0,np.minimum(hi,b)-np.maximum(lo,a)) for a,b in zip(edges[:-1],edges[1:])])
assert np.max(abs(A.sum(1)-abs(y-p)))<1e-12
r=np.where(q.price_firm.eq(1),'firm',np.where(q.seller_type.eq('dealer'),np.where(q.km.isna(),'dealer_missing','dealer_known'),np.where(q.km.isna(),'private_missing','private_known')))
rows=[]
for name,mask in [('all',np.ones(len(o),bool)),('missing_flex',np.isin(r,['dealer_missing','private_missing'])),('known_flex',np.isin(r,['dealer_known','private_known'])),*[(k,r==k) for k in sorted(set(r))]]:
    for i,(a,b) in enumerate(zip(edges[:-1],edges[1:])):
        total=A[mask,i].sum();under=A[mask&(y>p),i].sum();over=A[mask&(y<p),i].sum()
        rows.append(dict(segment=name,lo=a,hi=b,n_repeated=int(mask.sum()),mean_contribution=float(total/mask.sum()),global_contribution=float(total/len(o)),under_global=float(under/len(o)),over_global=float(over/len(o)),fraction_segment_loss=float(total/A[mask].sum())))
z=pd.DataFrame(rows);z.to_csv(O/'P146_BANDS.csv',index=False);print(z[z.segment.isin(['all','missing_flex','known_flex'])].to_string(index=False))
# Descriptive decision error near threshold with matched global MAE contribution.
rows=[]
for label,m in [('all',np.ones(len(o),bool)),*[(k,r==k) for k in sorted(set(r))]]:
    for c in [.0,.3,2,5,10,15,20]:
        a=(p<=c);b=(y<=c);rows.append(dict(segment=label,threshold=c,n_repeated=int(m.sum()),false_low=float(np.mean(a[m]&~b[m])),false_high=float(np.mean(~a[m]&b[m])),decision_error=float(np.mean(a[m]!=b[m]))))
pd.DataFrame(rows).to_csv(O/'P146_THRESHOLD_ERRORS.csv',index=False)
