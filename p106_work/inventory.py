"""Observable dealer inventory summaries. seller_id ONLY key for other-ad
aggregates, never embedded or used as individual fixed effect. No labels.
For all profiles, exclude the query row by its ID (alignment only)."""
import numpy as np,pandas as pd

def data(d):
    p=np.log(np.maximum(1,np.where(d.price_mad<1000,d.price_mad*1000,d.price_mad)))
    k=np.log1p(d.km.clip(0));eng=np.where(d.engine_l>10,d.engine_l/1000,d.engine_l);age=2019-d.reg_year
    return np.c_[p,k,age,eng,d.fiscal_power,d.price_firm,d.km.isna(),d.first_owner,d.phone_verified,d.service_history.eq('oui'),d.service_history.isna(),d.filter(regex='^opt_').sum(1),d.n_photos,np.log1p(d.desc_length),d.title_length,np.log1p(d.seller_n_ads),d.seller_since_months,d.post_month,d.version.isna(),d.color.isna(),d.gearbox.eq('Automatic'),d.fuel.eq('Diesel')].astype(float)

def profile(ref,q):
    a,b=data(ref),data(q)
    # In each matched inventory use other ads, regardless of outcome.
    groups=ref.groupby('seller_id').indices
    ids=ref.id.to_numpy();qid=q.id.to_numpy()
    cat=ref[['make','model','city','body_type','gearbox','fuel']].fillna('NA').astype(str).to_numpy()
    cq=q[['make','model','city','body_type','gearbox','fuel']].fillna('NA').astype(str).to_numpy()
    seller=q.seller_id.to_numpy();out=[]
    cols=[0,1,2,3,11,12,13,15,16]
    for i,s in enumerate(seller):
        ix=groups.get(s,np.array([],int));ix=ix[ids[ix]!=qid[i]]
        if len(ix)==0:
            out.append(np.r_[0.,np.zeros(22+2*len(cols)+6+7+8+8)]);continue
        v=a[ix];dist=b[i]-v
        n=len(ix);sh=n/(n+10)
        mn=np.divide(np.nansum(v,axis=0),np.maximum(np.isfinite(v).sum(0),1))
        var=np.divide(np.nansum((v-mn)**2,axis=0),np.maximum(np.isfinite(v).sum(0),1))
        # continuous within-inventory standardized position, plus percentage rank
        z=np.nan_to_num((b[i,cols]-mn[cols])/np.sqrt(var[cols]+.12),nan=0.)
        rank=(np.sum(v[:,cols]<b[i,cols],axis=0)+.5*np.sum(v[:,cols]==b[i,cols],axis=0))/np.maximum(np.isfinite(v[:,cols]).sum(0),1)-.5
        rank=np.where(np.isfinite(b[i,cols]),rank,0)
        match=(cat[ix]==cq[i]).mean(0)
        # within-seller dynamic change by post month, and by similar car/price
        w=np.exp(-abs(dist[:,17])/1.4)
        wt=w/(w.sum()+1e-6);near=(wt[:,None]*np.nan_to_num(v)).sum(0)
        qsel=[0,2,5,6,11,12,13,15]
        # Normalize temporal drift relative to own inventory.
        drift=near[qsel]-mn[qsel]
        d2=np.nan_to_num(dist[:,[0,2,3]],nan=1.)
        w2=np.exp(-.5*(d2[:,0]/.40)**2-.5*(d2[:,1]/4.)**2-.5*(d2[:,2]/.65)**2);w2*=.5+.5*(cat[ix,0]==cq[i,0])
        w2=w2/(w2.sum()+1e-6);near2=(w2[:,None]*np.nan_to_num(v)).sum(0)
        drift2=near2[qsel]-mn[qsel]
        extras=[np.log1p(n),np.log1p(n)/np.log1p(max(1,np.exp(b[i,15]))),float(np.mean(v[:,17]<b[i,17])),float(np.mean(v[:,17]==b[i,17])),np.log1p(len(np.unique(cat[ix,0]))),np.log1p(len(np.unique(cat[ix,2]))),np.log1p(len(np.unique(cat[ix,1])))]
        out.append(np.r_[np.log1p(n),sh*mn,sh*np.clip(z,-4,4),sh*rank,sh*match,extras,sh*drift,sh*drift2])
    z=np.asarray(out);assert z.shape[1]==70 and np.isfinite(z).all(),z.shape
    return z
