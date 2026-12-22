from surrogate import *
from aligned import matrices_for
from scipy.special import ndtri,ndtr,expit

def rank_predict(A,C,p,y,B,D,pv,pit,local,t3,s11,p94,flex):
    # All PIT in reference train only. Calibrate rank distribution in a fixed feature space.
    # Cross-fitted surrogate features themselves contain no historical PIT from reference query labels.
    pp=np.clip(pit,.003,.997);z=ndtri(pp)
    ranks={}
    for k,x,v in [('compact',C,D),('wide',A,B)]:
        m=HistGradientBoostingRegressor(loss='quantile',quantile=.5,max_iter=130,max_leaf_nodes=9,
                    min_samples_leaf=35,l2_regularization=12,learning_rate=.055,random_state=9502)
        m.fit(x,z);ranks[k]=ndtr(m.predict(v))
    cuts=np.arange(.05,1,.05);r=len(cuts)
    def exp(a):
        return np.column_stack([np.repeat(a,r,axis=0),np.tile(cuts,len(a))])
    m=HistGradientBoostingClassifier(max_iter=110,max_leaf_nodes=15,min_samples_leaf=70,l2_regularization=15,
               learning_rate=.06,monotonic_cst=[0]*C.shape[1]+[1],random_state=9502)
    m.fit(exp(C),(pp[:,None]<=cuts).ravel());g=np.maximum.accumulate(m.predict_proba(exp(D))[:,1].reshape(len(D),r),axis=1)
    ranks['ordinal']=np.array([np.interp(.5,np.r_[0,x,1],np.r_[0,cuts,1]) for x in g])
    ranks['pool']=np.mean(list(ranks.values()),axis=0)
    # Learn a monotone inverse, retaining a stronger known T3 quantile as anchor at inference.
    inv=[]
    def aug(a,u):return np.column_stack([a,ndtri(np.clip(u,.003,.997))])
    for lg in (False,True):
        m=HistGradientBoostingRegressor(loss='absolute_error',max_iter=165,max_leaf_nodes=17,min_samples_leaf=30,
               l2_regularization=10,learning_rate=.06,monotonic_cst=[0]*C.shape[1]+[1],random_state=9503)
        m.fit(aug(C,pp),np.log1p(y) if lg else y);inv.append((m,lg))
    def Q(u):
        out=[]
        for m,lg in inv:
            v=m.predict(aug(D,u));out.append(np.expm1(v) if lg else v)
        return np.clip(np.mean(out,axis=0),0,45)
    base=Q(local);res={}
    for k,u in ranks.items():
        for w in [.5,1.]:
            un=(1-w)*local+w*u;qq=Q(un);delta=qq-base
            # T3 is a true historical quantile on negotiable rows, no exact CDF reconstruction claimed.
            tnew=np.where(flex,np.clip(t3+delta,0,45),s11)
            res[f'rank_{k}_{w}']=.5*(tnew+s11)
            # Apply only a transport adjustment to the stronger P94 baseline, keeping firm rows untouched.
            res[f'p94adj_{k}_{w}']=np.where(flex,np.clip(p94+.5*delta,0,45),p94)
        res[f'absolute_{k}']=Q(u)
    return res

def run(job):
    seed,f=job;d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    z=np.load(ROOT/f'artifacts/research/campagne_p83_quater_reprise/fold_{seed}_{f}.npz')
    t,iv,A,C,p,B,D,pv,y,T4=matrices_for(seed,f,d)
    pit=z['pit_train'][np.argsort(z['train_idx'])];assert np.array_equal(np.sort(z['train_idx']),t)
    ref=pd.read_csv(ROOT/f'deliverables/P94/oof_{seed}.csv').set_index('idx').loc[iv];p94=ref.P94.to_numpy()
    res=rank_predict(A,C,p,y,B,D,pv,pit,z['local_level'],z['T3'],z['S11'],p94,d.price_firm.iloc[iv].eq(0).to_numpy())
    yv=d.discount.iloc[iv].to_numpy();pd.DataFrame(dict(idx=iv,fold=f,y=yv,P94=p94,T4=T4,**res)).to_csv(ROOT/f'p95_work/rank_{seed}_{f}.csv',index=False)
    print(seed,f,' '.join(f'{k}:{np.abs(v-yv).mean():.5f}' for k,v in res.items()),flush=True)
if __name__=='__main__':run((84471613,1))
