"""H2 : logit de survie à pentes partagées et écarts par bloc."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k] = '1'

import time
import numpy as np
from scipy.optimize import minimize, isotonic_regression
from scipy.special import expit
from research.campagne_p36 import model as p36

T = np.r_[0., .3, np.arange(1., 41.)]
edges = np.r_[0., (T[:-1]+T[1:])/2, 40.]
weights = np.diff(edges)/40
block = np.searchsorted([1., 6., 15.], T, side='right')


def vraw(d, eco):
    a,b,dd = eco
    m = d.km.isna().to_numpy(float)
    return np.column_stack([a,b,dd,m,d.reg_year.to_numpy(float),
        d.seller_type.eq('dealer').to_numpy(float),d.n_photos.to_numpy(float),
        d.service_history.eq('non').to_numpy(float),d.service_history.isna().to_numpy(float),a*m,dd*m])


def prepare(tr, q, et, eq):
    flex = tr.price_firm.eq(0).to_numpy()
    train = tr.iloc[np.flatnonzero(flex)].copy()
    et = tuple(v[flex] for v in et)
    design = p36.Design()
    x, _, _, _ = design.fit(train, et)
    xx, _, _, _ = design.transform(q, eq)
    v, vv = vraw(train, et), vraw(q, eq)
    med = np.nanmedian(v, axis=0)
    med = np.nan_to_num(med)
    v = np.where(np.isfinite(v), v, med)
    vv = np.where(np.isfinite(vv), vv, med)
    mean, std = v.mean(axis=0), v.std(axis=0)
    keep = std > 1e-12
    v, vv = (v[:,keep]-mean[keep])/std[keep], (vv[:,keep]-mean[keep])/std[keep]
    return x, v, train.discount.to_numpy(float), xx, vv


class Objective:
    def __init__(self, x, v, y, full, deadline):
        self.x,self.v,self.full,self.deadline = x,v,full,deadline
        self.y = (y[:,None] > T).astype(float)
        self.p,self.q,self.k = x.shape[1],v.shape[1] if full else 0,len(T)
        self.size = self.k+self.p+4*self.q
        self.calls = 0

    def unpack(self, theta):
        return theta[:self.k],theta[self.k:self.k+self.p],theta[self.k+self.p:].reshape(4,self.q)

    def __call__(self, theta):
        self.calls += 1
        if self.calls % 20 == 0 and time.perf_counter() > self.deadline:
            raise TimeoutError('Budget P42')
        c,b,g = self.unpack(theta)
        z = (self.x@b)[:,None]+c[None,:]
        if self.full:
            z = z+(self.v@g.T)[:,block]
        loss = np.mean((np.logaddexp(0,z)-self.y*z)@weights)
        loss += .001*(b@b)+.01*np.sum(g*g)+.00001*(c@c)
        dz = (expit(z)-self.y)*weights[None,:]/len(z)
        dc = dz.sum(axis=0)+.00002*c
        db = self.x.T@dz.sum(axis=1)+.002*b
        dg = np.zeros_like(g)
        if self.full:
            for j in range(4):
                dg[j] = self.v.T@dz[:,block==j].sum(axis=1)+.02*g[j]
        return float(loss),np.r_[dc,db,dg.ravel()]


def fit(x,v,y,xx,vv,full,deadline,check=False):
    obj = Objective(x,v,y,full,deadline)
    theta = np.zeros(obj.size)
    grad_error = None
    if check:
        rng = np.random.default_rng(420001)
        theta = rng.normal(0,.03,obj.size)
        direction = rng.normal(size=obj.size); direction /= np.linalg.norm(direction)
        eps = 1e-5
        f,g = obj(theta)
        finite = (obj(theta+eps*direction)[0]-obj(theta-eps*direction)[0])/(2*eps)
        grad_error = abs(finite-g@direction)
        if grad_error > 1e-6:
            raise RuntimeError(f'Gradient incorrect {grad_error}')
        theta[:] = 0
    res = minimize(obj,theta,jac=True,method='L-BFGS-B',
                   options=dict(maxiter=1000,ftol=1e-14,gtol=1e-7,maxls=40))
    _,grad = obj(res.x)
    gnorm = float(np.max(abs(grad)))
    if not np.isfinite(res.fun) or gnorm > 1e-5:
        raise RuntimeError(f'Non-convergence {res.message}, gradient {gnorm}, iterations {res.nit}')
    c,b,g = obj.unpack(res.x)
    z = (xx@b)[:,None]+c[None,:]
    if full:
        z = z+(vv@g.T)[:,block]
    raw = expit(z)
    cross = np.any(np.diff(raw,axis=1)>1e-12,axis=1)
    prob = np.array([isotonic_regression(row,weights=weights,increasing=False).x
                     if bad else row for row,bad in zip(raw,cross)])
    assert np.isfinite(prob).all() and np.max(np.diff(prob,axis=1))<1e-10
    pred = median(prob)
    return pred,prob,dict(iterations=int(res.nit),gradient_inf=gnorm,
        gradient_check_error=grad_error,objective=float(res.fun),crossing_fraction=float(cross.mean()))


def median(prob):
    out = np.empty(len(prob))
    for i,row in enumerate(prob):
        if row[0] <= .5:
            out[i] = 0.
        elif row[1] <= .5:
            out[i] = .3
        else:
            hit = np.flatnonzero(row[2:] <= .5)
            if not len(hit):
                out[i] = 40.
            else:
                j = int(hit[0]+2)
                out[i] = T[j-1]+(T[j]-T[j-1])*(row[j-1]-.5)/(row[j-1]-row[j])
    return np.clip(out,0,40)


def brier(y,prob):
    return ((prob-(y[:,None]>T))**2).mean(axis=0)


def integrated_3_15(scores):
    mask = (T>=3)&(T<=15)
    return float(np.trapezoid(scores[mask],T[mask]))
