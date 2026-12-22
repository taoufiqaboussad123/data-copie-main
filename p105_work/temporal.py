"""Unsupervised market competition features, no target, id or seller identity
predictor. Seller is used only to exclude comparators; months are ordered
within the observed same-year window, not exact dates."""
import numpy as np
from scipy.spatial.distance import cdist

def features(ref,q):
    def data(d):
        p=np.log(np.where(d.price_mad<1000,d.price_mad*1000,d.price_mad).clip(1))
        k=np.log1p(d.km.clip(0));eng=np.where(d.engine_l>10,d.engine_l/1000,d.engine_l)
        opts=d.filter(regex='^opt_').sum(1)
        x=np.c_[p,k,2019-d.reg_year,eng,opts,d.post_month,d.price_firm,d.seller_type.eq('dealer'),d.n_photos,d.ad_hour,d.ad_weekday,d.phone_verified]
        cat=d[['make','model','city','fuel','gearbox','body_type']].fillna('NA').astype(str).to_numpy()
        return x,cat,d[['lat','lon']].to_numpy(),d.seller_id.to_numpy()
    a,c,g,s=data(ref);b,e,h,t=data(q)
    rows=[]
    for start in range(0,len(q),128):
        sl=slice(start,start+128);x=b[sl];z=e[sl]
        eq=[z[:,i,None]==c[None,:,i] for i in range(6)]
        diff=x[:,None,:]-a[None,:,:]
        age=np.nan_to_num(diff[:,:,2],nan=4)
        eng=np.nan_to_num(diff[:,:,3],nan=.55)
        km=np.nan_to_num(diff[:,:,1],nan=.7)
        opts=np.nan_to_num(diff[:,:,4],nan=3)
        month=diff[:,:,5]
        dist=(age/4.)**2+np.minimum((eng/.65)**2,5)+2.8*(~eq[0])+2.2*(~eq[1])+.55*(~eq[3])+.6*(~eq[4])+.65*(~eq[5])+.20*np.minimum((km/.7)**2,8)+.04*opts**2
        geo=cdist(h[sl],g,'sqeuclidean')
        W=np.exp(-np.clip(dist/1.2,0,40))*(t[sl,None]!=s[None,:])
        p=a[:,0];valid=np.isfinite(p);W*=valid
        Wl=W*np.exp(-2.5*(~eq[2])-np.where(eq[2],np.minimum(geo/.0015,3),0))
        # Reference-only support. All quantities are weighted by observation comparability.
        out=[]
        for w0 in [W,Wl]:
            norm=w0.sum(1)+1e-12
            base=w0/norm[:,None]
            mu=(base*p).sum(1)
            for wm in [np.exp(-.5*(month/.65)**2), np.exp(-.5*(month/1.4)**2), (month>0)*np.exp(-abs(month)/1.7),(month<0)*np.exp(-abs(month)/1.7)]:
                w=w0*wm; den=w.sum(1); ww=(w+0.10*base)/(den[:,None]+.10)
                avg=(ww*p).sum(1)
                out += [x[:,0]-avg,avg-mu,np.log1p(den), (ww*(p<x[:,0,None])).sum(1), (ww*a[:,6]).sum(1), (ww*a[:,7]).sum(1),(ww*np.isfinite(a[:,1])).sum(1)]
            near=w0*np.exp(-.5*(month/1.0)**2)*np.exp(-abs(diff[:,:,0])/.35)
            out += [np.log1p(norm),np.log1p(near.sum(1)),(base*a[:,8]).sum(1)-x[:,8],(base*a[:,11]).sum(1)]
        # Market-wide local activity observed for similar price regime, irrespective of vehicle model
        local=np.exp(-np.minimum(geo/.001,12))*eq[2]*(t[sl,None]!=s[None,:])
        for scale in [.4,1.]:
            w=local*np.exp(-abs(diff[:,:,0])/scale)
            mass=w.sum(1)+1e-9
            wt=w*np.exp(-.5*(month/.8)**2)
            wt0=wt.sum(1)
            u=(wt+.1*w/mass[:,None])/(wt0[:,None]+.1)
            out.extend([np.log1p(wt0),np.log((wt0+.1)/(mass+.1)),(u*a[:,6]).sum(1),(u*a[:,7]).sum(1),(u*np.isfinite(a[:,1])).sum(1)])
        rows.append(np.column_stack(out))
    return np.concatenate(rows)
