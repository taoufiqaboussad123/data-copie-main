from surrogate import *
def job(j):
    k,it,iv=j;path=ROOT/f'p95_work/testfeatures_{k}.npz'
    if path.exists():return k
    d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    if k==4:q=pd.read_csv(ROOT/'artifacts/data/test.csv',usecols=lambda c:c!='n_messages')
    else:q=d.iloc[iv];assert not set(d.seller_id.iloc[it])&set(q.seller_id)
    A,C,p=feats(d.iloc[it],q)
    np.savez_compressed(path,it=it,iv=iv,id=q.id.to_numpy(str),A=A,C=C,p=p)
    print('TEST FEATURES',k,len(it),len(q),flush=True);return k
if __name__=='__main__':
    d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    jobs=[(k,a,b) for k,(a,b) in enumerate(GroupKFold(4).split(d,groups=d.seller_id))]+[(4,np.arange(len(d)),np.arange(3000))]
    with ProcessPoolExecutor(max_workers=5) as ex:list(ex.map(job,jobs))
