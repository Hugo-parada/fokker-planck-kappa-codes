# Kappa distributions and manufactured solution.

import numpy as np
from scipy.special import gamma


## Kappa distributions ##

def f_kappa(v, kappa):
    ck = gamma(kappa)/(np.sqrt(2*np.pi*kappa)*gamma(kappa - 0.5))
    return ck*(1 + v**2/(2*kappa))**(-kappa)


def f_kappa_regularized(v, kappa, a):
    return f_kappa(v, kappa)*np.exp(-a*v**2/2)


## Manufactured solution ##
# f_ex = f_{kappa,a}(1 + eps exp(-t)(C2 - c0))

def C2(v, kappa):
    L2 = 2*kappa
    return (v**2 - L2)/(v**2 + L2)


def C2p(v, kappa):
    L2 = 2*kappa
    return 4*L2*v/(v**2 + L2)**2


def C2pp(v, kappa):
    L2 = 2*kappa
    return 4*L2*(L2 - 3*v**2)/(v**2 + L2)**3


def cbar(kappa, a, Vq):
    w = f_kappa_regularized(Vq, kappa, a)
    return np.trapezoid(w*C2(Vq, kappa), Vq)/np.trapezoid(w, Vq)


def f_exact(t, v, kappa, a, eps, c0):
    return f_kappa_regularized(v, kappa, a)*(1 + eps*np.exp(-t)*(C2(v, kappa) - c0))


# Source S0 such that f_t = d_v(eta v f + d_v f) + exp(-t) S0
def source(v, kappa, a, eps, c0):
    w = f_kappa_regularized(v, kappa, a)
    g = C2(v, kappa) - c0
    logwp = -v/(1 + v**2/(2*kappa)) - a*v
    return -eps*w*(g + C2pp(v, kappa) + logwp*C2p(v, kappa))
