"""P2. Comparaison appariée prix affiché / transaction, sur les deux unités normalisées."""
from .distribution import net,inner_splits
from .validation import (D,T,Y,protocols,partitions,features,prep_dense,HGB,HGB_PARAMS,
                         correction,cols,clock,save,np,pd,sys)

def compare(p,fold,i,v,estimate=net,arms=('physique','net_normalise')):
    seed,grp=protocols[p]
    tr,va=T.iloc[i],T.iloc[v]
    ix=np.flatnonzero(tr.price_firm.eq(0))
    inner=inner_splits(tr.iloc[ix],seed+707+fold,grp,3)
    sub=[(ix[a],ix[b]) for a,b in inner]
    r={'idx':v}
    shared=0
    parts={k:[] for k in arms}
    bases={}
    seconds={k:0. for k in arms}
    for j,(aa,bb) in enumerate([(None,None)]+sub):
        outer=j==0
        train,valid=(tr,va) if outer else (tr.iloc[aa],tr.iloc[bb])
        rs=seed+100*fold if outer else seed+10000*fold+j-1
        start=clock()
        x,b=features(train,valid,'deux',rs,grp,not outer)
        shared+=clock()-start
        for k in arms:
            start=clock()
            x['marge_aux'],b['marge_aux'],value=estimate(train,valid,rs+37,grp,5 if outer else 3,affiche=k==arms[0])
            ai,bi=prep_dense(x,b)
            mask=train.price_firm.eq(0).to_numpy()
            cfg=dict(HGB_PARAMS,random_state=seed+fold if outer else seed+fold*1000+j-1)
            model=HGB(**cfg).fit(ai[mask],train.discount.to_numpy()[mask])
            pred=np.maximum(0,model.predict(bi))
            if outer:
                pred[va.price_firm.eq(1).to_numpy()]=0
                bases[k]=pred
                r[k+'_prix']=value
                xv=b.copy()
            else:
                meta=b[cols].copy()
                meta['base_oof_prediction']=pred
                meta.index=bb
                parts[k].append(meta)
            seconds[k]+=clock()-start
    for k in arms:
        start=clock()
        h=pd.concat(parts[k]).sort_index()
        assert np.array_equal(h.index,ix)
        r[k]=correction(h,xv,Y[i[ix]],bases[k],seed+fold)
        r[k+'_sec']=shared+seconds[k]+clock()-start
    return r

if __name__=='__main__':
    for p in sys.argv[1:]:
        for fold,(i,v) in enumerate(partitions(p),1):
            path=D/f'temoin_{p}_{fold}.npz'
            if path.exists(): continue
            start=clock()
            r=compare(p,fold,i,v)
            r['elapsed']=clock()-start
            save(path,**r)
            print(p,fold,r['elapsed'],{k:np.abs(Y[v]-r[k]).mean() for k in ['physique','net_normalise']},flush=True)
