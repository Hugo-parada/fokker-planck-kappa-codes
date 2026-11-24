# GS scheme: orthogonal polynomials for the weight f_{kappa,a}.

import numpy as np
from scipy.integrate import quad
from scipy.special import gamma
from scipy.linalg import lu_factor, lu_solve
import mpmath as mp
from common import f_kappa_regularized

mp.mp.dps = 25


## Functions ##

# Moments of f_{kappa,a} with the Whittaker function
def moment_kappa_reg(kappa, l, a):
    if l % 2 == 0:
        term1 = 2**((l + 1)/2)*gamma((l + 1)/2)*a**(kappa/2 - (l + 1)/4 - 1/2)
        term2 = kappa**(kappa/2 + (l + 1)/4 - 1/2)*np.exp(a*kappa/2)
        Wit = float(mp.whitw(1/2 - kappa/2 - (l + 1)/4, kappa/2 - (l + 1)/4, a*kappa))
        normck = gamma(kappa)/(np.sqrt(2*np.pi*kappa)*gamma(kappa - 0.5))
        result = normck*term1*term2*Wit
    else:
        result = 0
    return result


def vec_mom_reg(kappa, N, a):
    return np.array([moment_kappa_reg(kappa, i, a) for i in range(N+1)])


# Auxiliary polynomials q_n (modified Chebyshev algorithm)
def q_poly(n, a):
    Q = [np.poly1d([1])]
    if n >= 1:
        Q.append(np.poly1d([1, 0]))
    for i in range(2, n+1):
        q_n = np.poly1d([1, 0])*Q[i-1] - ((i - 1)/(1 + a))*Q[i-2]
        Q.append(q_n)
    return Q


def sigma_0l(kappa, l, a):
    Q = q_poly(l, a)
    moments = vec_mom_reg(kappa, l, a)
    return [np.dot(Q[i].c[::-1], moments[:i+1]) for i in range(l+1)]


# Modified Chebyshev algorithm: sigma_{n,l} and beta_n
def sigma_beta(N, kappa, a):
    sigma = np.zeros((N+1, 2*N+1))
    beta = np.zeros(N+1)

    sigma[0, :] = sigma_0l(kappa, 2*N, a)
    beta[0] = sigma[0, 0]

    for n in range(1, N+1):
        for l in range(n, 2*N+1-n):
            sigma[n, l] = sigma[n-1, l+1] + (l/(1 + a))*sigma[n-1, l-1]
            if n > 1:
                sigma[n, l] -= beta[n-1]*sigma[n-2, l]
        beta[n] = sigma[n, n]/sigma[n-1, n-1]

    return sigma, beta


# Orthogonal polynomials p_n
def poly_ortho(n, beta):
    P = [np.poly1d([1])]
    if n >= 1:
        P.append(np.poly1d([1, 0]))
    for i in range(2, n+1):
        p_n = np.poly1d([1, 0])*P[i-1] - beta[i-1]*P[i-2]
        P.append(p_n)
    return P


# Coefficients alpha_n = int f p_n / sigma_{n,n}
def project(P, sigma, fini_func):
    coef = []
    for n, p in enumerate(P):
        scale = np.sqrt(sigma[n, n])
        value, _ = quad(lambda v: fini_func(v)*p(v)/scale, -np.inf, np.inf, epsabs=1e-12, epsrel=1e-10, limit=500)
        coef.append(value/scale)
    return np.array(coef)


# Stiffness matrix theta (with chi and xi), alpha' = -Gamma^{-1} theta alpha
def theta_psi(P, beta, sigma, N, kappa, a):
    Gamma = np.diag(sigma)
    theta = np.zeros((2*N+1, 2*N+1))
    chi = np.zeros((2*N+1, 2*N+1))
    xi = np.zeros((2*N+1, 2*N+1))

    for l in range(2*N+1):
        if l % 2 != 0:
            dpl = P[l].deriv()
            coeffs = dpl.c[::-1]
            result = sum(coeffs[2*j]*moment_kappa_reg(kappa, 2*j, a) for j in range((l + 1)//2) if 2*j < len(coeffs))
            theta[1, l] = result
        chi[0, l] = theta[1, l]

    xi[1, 0] = Gamma[0]
    # P_1(v)=v: xi[k,0]=theta[1,k]
    xi[2:, 0] = theta[1, 2:]
    for k in range(N+1):
        for l in range(2*N+1-k):
            if k > 1 and l > 0:
                theta[k, l] = (theta[k-1, l+1] + beta[l]*theta[k-1, l-1] + chi[k-1, l]
                               - beta[k-1]*theta[k-2, l] - xi[k-1, l])
                xi[k, l] = (xi[k-1, l+1] + beta[l]*xi[k-1, l-1]
                            + (Gamma[l] if l == k-1 else 0) - beta[k-1]*xi[k-2, l])
            if k > 0:
                chi[k, l] = (chi[k-1, l+1] + beta[l]*chi[k-1, l-1]
                             - (Gamma[l] if l == k-1 else 0) - beta[k-1]*chi[k-2, l])

    return theta


def recover_fun_GS(coef, P, V, kappa, a):
    return sum(coef[n]*P[n](V)*f_kappa_regularized(V, kappa, a) for n in range(len(coef)))


# alpha' = -A alpha + exp(-t) S0, implicit Euler ('IE') or Crank-Nicolson ('CN')
def evolve_GS(alpha0, A, S0, dt, Nt, method):
    I = np.eye(len(alpha0))
    alpha = alpha0.copy()
    if method == 'IE':
        LU = lu_factor(I + dt*A)
        for n in range(Nt):
            alpha = lu_solve(LU, alpha + dt*np.exp(-(n + 1)*dt)*S0)
    else:
        LU = lu_factor(I + 0.5*dt*A)
        R = I - 0.5*dt*A
        for n in range(Nt):
            alpha = lu_solve(LU, R @ alpha + 0.5*dt*(np.exp(-n*dt) + np.exp(-(n + 1)*dt))*S0)
    return alpha
