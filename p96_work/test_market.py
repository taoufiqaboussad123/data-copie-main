from market import *
def run(j):
    k,it,iv=j;d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    q=pd.read_csv(ROOT/'artifacts/data/test.csv',usecols=lambda c:c!='n_messages') if k==4 else d.iloc[iv]
    if k<4:assert not set(d.seller_id.iloc[it])&set(q.seller_id)
    p=ROOT/f'p96_work/test_market_{k}.npz'
    if not p.exists():np.savez_compressed(p,it=it,iv=iv,id=q.id.to_numpy(str),M=market(d.iloc[it],q))
    print('test market',k,flush=True)
if __name__=='__main__':
    d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    jobs=[(k,a,b) for k,(a,b) in enumerate(GroupKFold(4).split(d,groups=d.seller_id))]+[(4,np.arange(len(d)),np.arange(3000))]
    with ProcessPoolExecutor(max_workers=5) as ex:list(ex.map(run,jobs))
