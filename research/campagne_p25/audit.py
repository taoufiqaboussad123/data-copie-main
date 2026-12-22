"""Inventory installed estimator defaults and prior evidence, without fitting."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import sys, json, hashlib, platform
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
import numpy, pandas, scipy, sklearn, lightgbm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from lightgbm import LGBMRegressor
from kit.research_missingness_local_20261213 import HGB_PARAMS, RESIDUAL_PARAMS
from research.campagne_p25.run import CONFIGS
out=Path(__file__).resolve().parent
files=['research/submission8/prepare.py','research/campagne_p20/run_p20a.py',
       'research/campagne_p20/run_p20d.py','kit/research_missingness_local_20261213.py',
       'kit/research_features.py','research/campagne_p20/AUDIT.md',
       'research/submission8/manifest.json','data/train.csv']
report={'versions':{m.__name__:m.__version__ for m in (numpy,pandas,scipy,sklearn,lightgbm)},
 'python':platform.python_version(),
 'main_hgb':HistGradientBoostingRegressor(**HGB_PARAMS).get_params(),
 'residual_hgb':HistGradientBoostingRegressor(**RESIDUAL_PARAMS).get_params(),
 'ridge':Ridge(alpha=1.5,solver='lsqr',tol=1e-6).get_params(),
 'categorical':OneHotEncoder(handle_unknown='ignore',min_frequency=10,sparse_output=False).get_params(),
 'numeric':SimpleImputer(strategy='median',add_indicator=True).get_params(),
 'market_explicit':dict(objective='regression_l1',n_estimators=350,num_leaves=20,
     learning_rate=.03,min_child_samples=35,reg_lambda=5,n_jobs=4),
 'market_defaults':LGBMRegressor().get_params(),
 'weights':{'A':.5,'historical':.25,'diversified':.25},
 'configs':CONFIGS,'prior_evidence':{
 'main':'Ancien HGB testé sur ancien pipeline (P2/P3), pas de recherche imbriquée des capacités dans S8.',
 'ridge':'alpha 1.5 fixe depuis P2/P3. P9 changeait la cible lambda, pas alpha.',
 'residual':'Ablation et graines évaluées P20-B, paramètres de capacité non optimisés dans S8.',
 'market':'Références de prix comparées antérieurement, paramètres LightGBM fixes dans S8.',
 'encoding':'Fréquence OHE 10 fixe dans S8. P24 a comparé un autre encodage.'},
 'sha256':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files}}
(out/'audit.json').write_text(json.dumps(report,indent=2,default=str),encoding='utf-8')
