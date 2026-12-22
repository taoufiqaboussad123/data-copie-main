from surrogate import *
from aligned import matrices_for

def ord_anchor(C,y,p,D,pv,anchors):
    r=len(CUTS)
    def xx(a,p):
        c=np.tile(CUTS,len(a));v=np.repeat(p,r)
        return np.column_stack([np.repeat(a,r,axis=0),c,np.log1p(c),c-v,np.log1p(c)-np.log1p(v)])
    m=HistGradientBoostingClassifier(max_iter=135,max_leaf_nodes=19,min_samples_leaf=90,l2_regularization=15,
         learning_rate=.055,monotonic_cst=[0]*C.shape[1]+[1]*4,random_state=95)
    m.fit(xx(C,p),(y[:,None]<=CUTS).ravel())
    out={}
    for k,target in anchors.items():
        for w in [.5,1.]:
            pp=(1-w)*pv+w*target;dq=D.copy();dq[:,:3]=np.maximum(0,dq[:,:3]+(pp-pv)[:,None])
            F=np.maximum.accumulate(m.predict_proba(xx(dq,pp))[:,1].reshape(len(dq),r),axis=1)
            out[k+str(w)]=median(np.array([np.interp(GRID,CUTS,f) for f in F]))
    return out

def run(job):
    s,f=job;d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    t,iv,A,C,p,B,D,pv,y,T4=matrices_for(s,f,d)
    ref=pd.read_csv(ROOT/f'deliverables/P94/oof_{s}.csv').set_index('idx').loc[iv]
    z=np.load(ROOT/f'artifacts/research/campagne_p83_quater_reprise/fold_{s}_{f}.npz')
    p94=ref.P94.to_numpy()
    res=ord_anchor(C,y,p,D,pv,{'P94':p94,'S11':z['S11'],'T3':z['T3'],'blend':.5*(p94+T4)})
    yv=d.discount.iloc[iv].to_numpy();pd.DataFrame(dict(idx=iv,y=yv,fold=f,P94=p94,**res)).to_csv(ROOT/f'p95_work/anchor_{s}_{f}.csv',index=False)
    print(s,f,' '.join(f'{k}:{abs(yv-v).mean():.5f}' for k,v in res.items()),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=5) as ex:list(ex.map(run,[(s,f) for s in [84471613,84471614] for f in range(1,6)]))
