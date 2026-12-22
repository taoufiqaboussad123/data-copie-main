from pathlib import Path
import json
import numpy as np
from research.campagne_p24.loss import loss, derivatives

OUT=Path(__file__).resolve().parent

def check():
    r=np.array([-20.,-3.,-.3,0.,.3,3.,20.]); rows=[]
    for delta in (.5,2.):
        h=1e-4; h2=1e-3
        g,c=derivatives(r,delta)
        ng=(loss(r+h,delta)-loss(r-h,delta))/(2*h)
        nc=(loss(r+h2,delta)-2*loss(r,delta)+loss(r-h2,delta))/(h2*h2)
        ge=float(np.max(abs(g-ng))); ce=float(np.max(abs(c-nc)))
        assert ge<1e-6 and ce<1e-5 and np.all(c>0) and np.allclose(g,-g[::-1])
        rows.append({'delta':delta,'max_gradient_error':ge,'max_curvature_error':ce})
    return {'status':'PASS','residuals':r.tolist(),'checks':rows,
            'gradient':'r / sqrt(r^2 + delta^2)', 'curvature':'delta^2 / (r^2 + delta^2)^(3/2)'}

if __name__=='__main__':
    report=check(); (OUT/'derivative_check.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
