"""Independent-chain selection and measurement for (1+alpha*(H-mu))|psi>."""
import numpy as np


def _alpha(train):
    """Lowest Ritz vector in basis {psi, (D-<D>)psi/sqrt(var)}."""
    m1,m2,m3 = np.moveaxis(train[..., :3],-1,0)
    v = m2-m1*m1
    tol = 64*np.finfo(float).eps*np.maximum(1.,abs(m2)+m1*m1)
    with np.errstate(divide="ignore",invalid="ignore",over="ignore"):
        gap = (m3 - 2*m1*m2 + m1**3)/v - m1
        disc = np.hypot(gap,2*np.sqrt(v))
        # Lowest eigenvalue minus m1, evaluated without subtractive loss.
        delta = np.where(gap >= 0,-2*v/(gap+disc),.5*(gap-disc))
        denom = v-m1*delta
        alpha = np.where(abs(denom)>64*np.finfo(float).eps*(abs(v)+abs(m1*delta)),
                         delta/denom, np.nan)
    return np.where(v>tol,alpha,np.where(v>=-tol,0.,np.nan))


def _points(validation, alpha, mu, sites):
    m1,m2,m3,m4 = np.moveaxis(validation,-1,0)[...,None]
    a = np.stack([np.zeros_like(alpha),.5*alpha,alpha],axis=-1)
    u = 1/np.hypot(1.,a)
    v = a*u
    norm = u*u + 2*u*v*m1 + v*v*m2
    with np.errstate(divide="ignore",invalid="ignore"):
        d = (u*u*m1 + 2*u*v*m2 + v*v*m3)/norm
        d2 = (u*u*m2 + 2*u*v*m3 + v*v*m4)/norm
    ok = norm > 64*np.finfo(float).eps*(u*u+abs(2*u*v*m1)+v*v*abs(m2))
    return np.where(ok,(mu+d)/sites,np.nan), np.where(ok,(d2-d*d)/sites**2,np.nan)


def _fit(x,y):
    dx = x-x.mean(axis=-1,keepdims=True)
    dy = y-y.mean(axis=-1,keepdims=True)
    spread = np.sum(dx*dx,axis=-1)
    reliable = np.ptp(x,axis=-1) > 100*np.finfo(float).eps*np.maximum(1.,abs(x).max(axis=-1))
    with np.errstate(divide="ignore",invalid="ignore"):
        m = np.where(reliable,np.sum(dx*dy,axis=-1)/spread,np.nan)
    return y.mean(axis=-1)-m*x.mean(axis=-1),m


def _number(value):
    return float(value) if np.isfinite(value) else None


def _ci(samples):
    vals = samples[np.isfinite(samples)]
    return np.quantile(vals,[.025,.975]).tolist() if len(vals)>1 else [None,None]


def _se(samples):
    vals = samples[np.isfinite(samples)]
    return float(vals.std(ddof=1)) if len(vals)>1 else None


def analyze(moments, mu, sites, rng=20261209, nboot=2048):
    """Return JSON-safe point summaries and paired whole-chain bootstrap arrays.

    Rows of each chain contain real estimators for <D>,...,<D^4>, D=H-mu.
    mu is a total energy. All reported energies/variances are per site/per
    site squared. Source data must already include any support-node correction
    required by the chosen moment estimators.
    """
    raw = np.asarray(moments,dtype=float)
    if (raw.ndim != 3 or raw.shape[-1]!=4 or raw.shape[0]<4 or raw.shape[1]<1
            or sites<=0 or nboot<2 or not np.isfinite(raw).all() or not np.isfinite(mu)):
        raise ValueError("Need finite moments (chains>=4, time>=1, 4), finite mu, sites>0, nboot>=2")
    chains = raw.mean(axis=1)
    train, valid = chains[::2],chains[1::2]
    rg = np.random.default_rng(rng)
    tr = train[rg.integers(len(train),size=(nboot,len(train)))].mean(axis=1)
    va = valid[rg.integers(len(valid),size=(nboot,len(valid)))].mean(axis=1)
    # Leading row is the estimate on all original chains. Remaining rows
    # reselect alpha independently and retain pairing of all three points.
    al = _alpha(np.vstack([train.mean(axis=0),tr]))
    e,v = _points(np.vstack([valid.mean(axis=0),va]),al,mu,sites)
    z,s = _fit(v,e)
    p,ps = _fit(v[:,1:],e[:,1:])
    bootstrap = dict(alpha=al[1:],energy=e[1:],variance=v[1:],intercept=z[1:],
                     pair_intercept=p[1:],slope=s[1:],pair_slope=ps[1:])
    def point(j):
        return dict(fraction=[0.,.5,1.][j], alpha=_number(al[0]*[0.,.5,1.][j]),
                    energy=_number(e[0,j]), variance=_number(v[0,j]),
                    energy_se=_se(e[1:,j]), variance_se=_se(v[1:,j]),
                    energy_ci95=_ci(e[1:,j]), variance_ci95=_ci(v[1:,j]))
    variance_span = np.ptp(v[0])
    gap = e[1:,2]-e[1:,0]
    diff = z[1:]-p[1:]
    variance_tolerance = 128*np.finfo(float).eps*np.maximum(1.,(e-mu/sites)**2)
    result = dict(alpha=_number(al[0]),alpha_ci95=_ci(al[1:]),points=[point(i) for i in range(3)],
                  intercept=_number(z[0]),intercept_ci95=_ci(z[1:]),
                  pair_intercept=_number(p[0]),pair_intercept_ci95=_ci(p[1:]),
                  intercept_minus_pair_ci95=_ci(diff), slope=_number(s[0]),slope_ci95=_ci(s[1:]),
                  energy_change=_number(e[0,2]-e[0,0]),energy_change_ci95=_ci(gap),
                  total_energy_shift=float(mu),sites=int(sites),chains_train=len(train),
                  chains_validation=len(valid),samples_per_chain=raw.shape[1],
                  nboot=int(nboot),valid_boot=int(np.isfinite(z[1:]).sum()),
                  valid_pair_boot=int(np.isfinite(p[1:]).sum()),
                  diagnostics=dict(negative_observed_variance=bool(np.any(v[0]<-variance_tolerance[0])),
                                   zero_outside_sampled_variances=bool(np.all(v[0]>0) or np.all(v[0]<0)),
                                   variance_span=_number(variance_span),
                                   zero_distance_in_spans=_number(np.min(abs(v[0]))/variance_span)
                                                         if variance_span>0 else None,
                                   variance_monotone_decreasing=bool(np.all(np.diff(v[0])<=0)),
                                   heldout_endpoint_higher=bool(e[0,2]>e[0,0]),
                                   intercept_above_best_point=bool(z[0]>np.min(e[0])),
                                   bootstrap_negative_variance_fraction=float(
                                       np.any(v[1:]<-variance_tolerance[1:],axis=1).mean()),
                                   bootstrap_nonfinite_alpha=int(np.count_nonzero(~np.isfinite(al[1:])))))
    return result,bootstrap
