"""Check archived outputs and inference identities without fitting models."""
from common import *
from sklearn.model_selection import KFold
from scipy.special import logsumexp

def main():
    d=load(); y=d.discount.to_numpy(float); folds=list(KFold(5,shuffle=True,random_state=220319).split(d))
    info=json.loads((OUT/'run_info.json').read_text(encoding='utf-8'))
    for key,file in [('script_sha256','worker.py'),('model_sha256','model.py'),
                     ('common_sha256','common.py'),('protocol_sha256','PROTOCOLE.md')]:
        assert info[key]==sha(OUT/file),file
    diagnostics=[]; max_post=0.; max_med=0.; max_mix=0.; max_norm=0.
    for f,(it,iv) in enumerate(folds,1):
        with np.load(OUT/f'fold_{f}.npz',allow_pickle=False) as zz, \
             np.load(OUT/f'params_{f}.npz',allow_pickle=False) as pp, \
             np.load(ROOT/f'research/campagne_p22/fold_{f}.npz',allow_pickle=False) as old:
            assert np.array_equal(zz['idx'],iv) and np.array_equal(old['idx'],iv)
            flex=zz['flex']; assert np.array_equal(flex,d.iloc[iv].price_firm.eq(0).to_numpy())
            s9=.75*old['s8']+.25*old['shared']; assert np.array_equal(s9,zz['s9'])
            assert np.array_equal(zz['inv'][~flex],s9[~flex])
            for name,ll in [('inv',zz['loglike']),('inv0',zz['loglike0'])]:
                lp=np.log(np.maximum(zz['prob_prior'],1e-300))+ll
                pred=np.exp(lp-logsumexp(lp,axis=1,keepdims=True))
                max_post=max(max_post,float(abs(pred-zz['prob_'+name]).max()))
            support=[(pp[f'support_{j}'],pp[f'cdf_{j}']) for j in range(8)]
            train=d.iloc[it]; ty=train.loc[train.price_firm.eq(0),'discount'].to_numpy(float)
            for j,(v,c) in enumerate(empirical_support(ty,classes(ty))):
                assert np.array_equal(v,support[j][0]) and np.array_equal(c,support[j][1])
            for name in ('prior','direct','inv','inv0','clip'):
                prob=zz['prob_'+name]; max_norm=max(max_norm,float(abs(prob.sum(axis=1)-1).max()))
                max_med=max(max_med,float(abs(median(prob,support)-zz[name][flex]).max()))
            max_mix=max(max_mix,float(abs(zz['mix_inv'][flex]-(s9[flex]+zz['inv'][flex])/2).max()))
            names=pp['all_names'].tolist()+pp['tech_names'].tolist()
            assert not any(n in names for n in ('discount','price_mad','n_messages','seller_id','id'))
            diagnostics.append(json.loads((OUT/f'fold_{f}.json').read_text(encoding='utf-8'))['models'])
    assert max_post<1e-12 and max_med<1e-12 and max_mix<1e-12 and max_norm<1e-10
    result=dict(folds=5,posterior_reconstruction_max=max_post,median_reconstruction_max=max_med,
        blend_reconstruction_max=max_mix,normalization_max=max_norm,
        max_gradient_check=max(v['gradient_check'] for fold in diagnostics for v in fold.values()),
        max_final_gradient=max(v['gradient_max'] for fold in diagnostics for v in fold.values()),
        price_logscale_range=[float(min(v for fold in diagnostics for mode in ('inv','inv0') for v in fold[mode]['log_scales'])),
                              float(max(v for fold in diagnostics for mode in ('inv','inv0') for v in fold[mode]['log_scales']))],
        supports_verified_train_only=True,forbidden_feature_names_absent=True,reserved_seeds_used=[])
    (OUT/'audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8'); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
