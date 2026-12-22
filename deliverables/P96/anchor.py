from p95_core import *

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

