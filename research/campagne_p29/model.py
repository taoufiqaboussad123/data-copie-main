"""Regularized censored and truncated positive-concession distributions."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, log_expit, logit

KNOTS = np.array([.35, 1.5, 3., 5., 8., 12., 18., 25., 40.])
ANCHOR = 3
REG = .001

def basis(z):
    z = np.atleast_1d(np.asarray(z, float))
    left, right = KNOTS[:-1], KNOTS[1:]
    b = np.clip(z[:, None] - left, 0, right-left)
    b[:, 0] += np.minimum(z-KNOTS[0], 0)
    b[:, -1] += np.maximum(z-KNOTS[-1], 0)
    ref = np.clip(5.-left, 0, right-left)
    return b-ref

def numeric(raw, features):
    return pd.DataFrame(dict(A=features['aux_A'].to_numpy(), B=features['aux_B'].to_numpy(),
        market=features['market_log_price_gap_oof'].to_numpy(), year=raw.reg_year.to_numpy(float),
        km=np.log1p(raw.km.clip(lower=0).to_numpy(float)), photos=raw.n_photos.to_numpy(float)))

class Design:
    def __init__(self, raw, features):
        a = numeric(raw, features)
        self.med = a.median().fillna(0).to_numpy(float)
        self.std = a.std().fillna(1).clip(lower=1e-6).to_numpy(float)
        _, _, cats = self._cats(raw, fit=True)
        self.cats = cats

    def _cats(self, raw, fit=False):
        frame = raw[['city', 'seller_type', 'service_history', 'price_firm']].astype('string').fillna('__NA__')
        d = pd.get_dummies(frame, dtype=float)
        if not fit:
            d = d.reindex(columns=self.cats, fill_value=0.)
        return d.to_numpy(float), len(d), list(d.columns)

    def transform(self, raw, features):
        a = numeric(raw, features).to_numpy(float)
        missing = ~np.isfinite(a)
        v = np.clip((np.where(missing, self.med, a)-self.med)/self.std, -4, 4)
        spl = [v]
        for k in (-1., 0., 1.):
            spl.append(np.maximum(v[:, :4]-k, 0))
        km_missing = raw.km.isna().to_numpy(float)
        firm = raw.price_firm.to_numpy(float)
        cats, n, _ = self._cats(raw)
        X = np.column_stack([np.ones(n), *spl, missing.astype(float), km_missing,
                             v[:, 0]*km_missing, cats])
        W = np.column_stack([np.ones(n), v[:, 3], km_missing, firm])
        return X, W

def shape(theta, B):
    ell = np.insert(theta, ANCHOR, 0.)
    slopes = np.exp(ell)
    den = float(basis([12.])[0] @ slopes)
    h = (B @ slopes)/den
    grad = ((B*slopes) - h[:, None]*(basis([12.])[0]*slopes))/den
    return h, np.delete(grad, ANCHOR, axis=1)

class Distribution:
    def __init__(self, mode):
        assert mode in ('censored', 'truncated')
        self.mode = mode

    def setup(self, X, W, y):
        mask = y > (0 if self.mode == 'censored' else .3)
        X, W, y = X[mask], W[mask], y[mask]
        assert len(y) > 30
        self.dim, self.wdim = X.shape[1], W.shape[1]
        lo = np.maximum(.35, y-.05); hi = y+.05
        return X, W, y, basis(lo), basis(hi), basis([.35])

    def objective(self, p, data, penalty=True):
        X, W, y, blo, bhi, b0 = data
        d, w = self.dim, self.wdim
        beta, gamma, theta = p[:d], p[d:d+w], p[d+w:]
        eta = X @ beta
        v = W @ gamma / 2
        s = 2*np.tanh(v); ds = 1-np.tanh(v)**2
        inv = np.exp(-s)
        hl, ghl = shape(theta, blo); hh, ghh = shape(theta, bhi)
        h0, gh0 = shape(theta, b0)
        a, b, t0 = (hl-eta)*inv, (hh-eta)*inv, (h0-eta)*inv
        tail = y > .3
        ll = np.zeros(len(y)); da = np.zeros(len(y)); db = np.zeros(len(y)); dt = np.zeros(len(y))
        gap = b[tail]-a[tail]
        if np.any(gap <= 0) or not np.isfinite(gap).all():
            raise FloatingPointError('Non-increasing CDF')
        ll[tail] = log_expit(b[tail])+log_expit(-a[tail])+np.log(-np.expm1(-gap))
        vgap = 1/np.expm1(np.minimum(gap, 700))
        da[tail] = -expit(a[tail])-vgap
        db[tail] = expit(-b[tail])+vgap
        if self.mode == 'censored':
            ll[~tail] = log_expit(t0[~tail]); dt[~tail] = expit(-t0[~tail])
        else:
            ll[tail] -= log_expit(-t0[tail]); dt[tail] = expit(t0[tail])
        geta = -(da+db+dt)*inv
        gs = -(da*a+db*b+dt*t0)
        gh = ((da*inv)[:, None]*ghl + (db*inv)[:, None]*ghh).sum(axis=0)
        gh += float(np.sum(dt*inv))*gh0[0]
        n = len(y)
        grad = -np.r_[X.T @ geta, W.T @ (gs*ds), gh]/n
        loss = -float(ll.mean())
        if penalty:
            ell = np.insert(theta, ANCHOR, 0.); dif = np.diff(ell)
            loss += REG*(beta[1:]@beta[1:]+gamma[1:]@gamma[1:]+dif@dif)
            grad[1:d] += 2*REG*beta[1:]
            grad[d+1:d+w] += 2*REG*gamma[1:]
            ge = np.zeros(len(ell)); ge[:-1] -= 2*REG*dif; ge[1:] += 2*REG*dif
            grad[d+w:] += np.delete(ge, ANCHOR)
        return loss, grad

    def fit(self, X, W, y, deadline):
        import time
        data = self.setup(X, W, y)
        p = np.zeros(self.dim+self.wdim+len(KNOTS)-2)
        yy = data[2]
        p[0] = (np.median(yy)-5)/7
        scale = np.clip(np.log(max(np.std(yy)/7*np.sqrt(3)/np.pi, .1)), -1.8, 1.8)
        p[self.dim] = 2*np.arctanh(scale/2)
        fun = lambda v: self.objective(v, data)
        _, g = fun(p); checks = [0, self.dim-1, self.dim, self.dim+self.wdim-1,
                                self.dim+self.wdim, len(p)-1]
        errors = []
        for j in checks:
            plus, minus = p.copy(), p.copy(); plus[j] += 1e-5; minus[j] -= 1e-5
            fd = (fun(plus)[0]-fun(minus)[0])/2e-5
            errors.append(abs(fd-g[j]))
        if max(errors) > 1e-4:
            raise RuntimeError(f'Gradient check failed: {max(errors)}')
        def bounded(v):
            if time.perf_counter() > deadline:
                raise TimeoutError('P29 budget exhausted')
            return fun(v)
        bounds = [(None, None)]*(self.dim+self.wdim) + [(-5., 5.)]*(len(KNOTS)-2)
        opt = minimize(bounded, p, jac=True, method='L-BFGS-B', bounds=bounds,
                       options=dict(maxiter=500, ftol=1e-9, gtol=1e-5, maxls=40))
        self.params = opt.x
        self.info = dict(success=bool(opt.success), message=str(opt.message), iterations=int(opt.nit),
            objective=float(opt.fun), gradient_max=float(abs(opt.jac).max()),
            gradient_check_max=float(max(errors)))
        if not opt.success or not np.isfinite(opt.x).all():
            raise RuntimeError(f'{self.mode} optimization failed: {self.info}')
        return self

    def components(self, X, W):
        d, w = self.dim, self.wdim
        return X@self.params[:d], np.exp(2*np.tanh(W@self.params[d:d+w]/2)), self.params[d+w:]

    def predict(self, X, W, p0, pm=None):
        eta, sigma, theta = self.components(X, W)
        out = np.zeros(len(p0)); active = p0 < .5
        u = np.clip((.5-p0)/np.maximum(1-p0, 1e-12), 1e-12, 1-1e-12)
        if pm is None:
            t = logit(u)
            h0, _ = shape(theta, basis([.35]))
            at_min = (eta+sigma*t <= h0[0]) & active
        else:
            at_min = (u <= pm) & active
            h0, _ = shape(theta, basis([.35]))
            t0 = (h0[0]-eta)/sigma
            v = np.clip((u-pm)/np.maximum(1-pm, 1e-12), 0, 1-1e-12)
            surv = np.clip(expit(-t0)*(1-v), 1e-15, 1-1e-15)
            t = np.log1p(-surv)-np.log(surv)
        h = eta+sigma*t
        z = self.inverse(theta, h)
        out[active] = np.clip(np.floor(z[active]*10+.5)/10, .3, 100)
        out[at_min] = .3
        return out

    @staticmethod
    def inverse(theta, h):
        hk, _ = shape(theta, basis(KNOTS))
        z = np.interp(h, hk, KNOTS)
        low, high = h < hk[0], h > hk[-1]
        z[low] = KNOTS[0]+(h[low]-hk[0])/(hk[1]-hk[0])*(KNOTS[1]-KNOTS[0])
        z[high] = KNOTS[-1]+(h[high]-hk[-1])/(hk[-1]-hk[-2])*(KNOTS[-1]-KNOTS[-2])
        return z

    def tail_quantiles(self, X, W, levels):
        eta, sigma, theta = self.components(X, W)
        h0, _ = shape(theta, basis([.35]))
        t0 = (h0[0]-eta)/sigma
        log_surv = log_expit(-t0[:, None])+np.log1p(-np.asarray(levels))[None, :]
        t = np.log(-np.expm1(log_surv))-log_surv
        h = eta[:, None]+sigma[:, None]*t
        z = self.inverse(theta, h.ravel()).reshape(h.shape)
        return np.clip(np.floor(z*10+.5)/10, .4, 100)

    def min_probability(self, X, W):
        eta, sigma, theta = self.components(X, W)
        h0, _ = shape(theta, basis([.35]))
        return expit((h0[0]-eta)/sigma)
