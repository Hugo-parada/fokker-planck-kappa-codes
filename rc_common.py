# Rational Chebyshev (RC) scheme, a=0.

import numpy as np
from scipy.special import gamma
from scipy.linalg import lu_factor, lu_solve
from common import f_kappa


## Functions ##

# Rational Chebyshev basis T_n, L=sqrt(2 kappa)
def Chebyshev(N, kappa):
    L = np.sqrt(2*kappa)

    def T(v, n):
        phi = (v/L)/np.sqrt(1 + (v/L)**2)
        T0 = np.ones_like(v)
        if n == 0:
            return T0
        T1 = phi
        for j in range(1, n):
            T0, T1 = T1, 2*phi*T1 - T0
        return T1

    return [lambda v, n=n: T(v, n) for n in range(N+1)]


# Even coefficients a_0, a_2, ..., a_N
# v = L cot(theta) and midpoint rule on (0, pi)
def calcul_coef(N, f, kappa, Nq=256):
    L = np.sqrt(2*kappa)
    theta = (np.arange(Nq) + 0.5)*np.pi/Nq
    Vq = L/np.tan(theta)
    ups = np.sin(theta)*np.sqrt(f_kappa(Vq, kappa)/L)
    values = f(Vq)/ups
    return np.array([(1 if n == 0 else 2)*np.mean(values*np.cos(n*theta)) for n in range(0, N+1, 2)])


# Matrix [T_0(V), T_2(V), ..., T_{2 Npar}(V)]
def TB_matrix(Npar, V, kappa):
    TB = Chebyshev(2*Npar, kappa)
    return np.stack([TB[k](V) for k in range(0, 2*Npar+1, 2)], axis=1)


def recover_fun_RC(TB_mat, coef, V, kappa):
    L = np.sqrt(2*kappa)
    ups = ((1/(1 + (V/L)**2))/L*f_kappa(V, kappa))**0.5
    return TB_mat @ coef*ups


# Pentadiagonal matrix M, a' = M a
def matrix_penta(N, kappa):
    M = np.zeros((N+1, N+1))

    # j = 0
    M[0, 0] = -(kappa - 1)**2/(16*kappa)
    M[1, 0] = -(kappa - 1)/(4*kappa)
    M[2, 0] = (kappa - 1)*(kappa + 3)/(16*kappa)

    # j = 1
    M[0, 1] = -(kappa - 1)/(8*kappa)
    M[1, 1] = -(25 + kappa*(kappa - 6))/(32*kappa)
    M[2, 1] = (9 - kappa)/(8*kappa)
    M[3, 1] = (-12 + (kappa - 1)*(kappa + 3))/(32*kappa)

    # j = 2 to N-2
    for j in range(2, N-1):
        n = 2*j
        M[j-2, j] = (-n*(n - 4) + (kappa - 1)*(kappa + 3))/(32*kappa)
        M[j-1, j] = (n*(n - 2) - (kappa - 1))/(8*kappa)
        M[j, j] = (-3*n**2 - (kappa - 1)**2)/(16*kappa)
        M[j+1, j] = (n*(n + 2) - (kappa - 1))/(8*kappa)
        M[j+2, j] = (-n*(n + 4) + (kappa - 1)*(kappa + 3))/(32*kappa)

    # j = N-1
    j = N - 1
    n = 2*j
    M[j-2, j] = (-n*(n - 4) + (kappa - 1)*(kappa + 3))/(32*kappa)
    M[j-1, j] = (n*(n - 2) - (kappa - 1))/(8*kappa)
    M[j, j] = (-3*n**2 - (kappa - 1)**2)/(16*kappa)
    M[j+1, j] = (n*(n + 2) - (kappa - 1))/(8*kappa)

    # j = N
    j = N
    n = 2*j
    M[j-2, j] = (-n*(n - 4) + (kappa - 1)*(kappa + 3))/(32*kappa)
    M[j-1, j] = (n*(n - 2) - (kappa - 1))/(8*kappa)
    M[j, j] = (-3*n**2 - (kappa - 1)**2)/(16*kappa)

    return M


# Mass from the even coefficients
def mass_RC(coef, kappa):
    ck = gamma(kappa)/(np.sqrt(2*np.pi*kappa)*gamma(kappa - 0.5))
    moments = np.zeros(len(coef))
    moments[0] = np.sqrt(np.pi)*gamma(kappa/2)/gamma((kappa + 1)/2)
    for j in range(len(coef) - 1):
        moments[j+1] = moments[j]*(2*j - kappa + 1)/(2*j + kappa + 1)
    return np.sqrt(ck*np.sqrt(2*kappa))*np.dot(coef, moments)


# a' = M a + exp(-t) S0, implicit Euler ('IE') or Crank-Nicolson ('CN')
def evolve_RC(coef0, M, S0, dt, Nt, method):
    I = np.eye(len(coef0))
    coef = coef0.copy()
    if method == 'IE':
        LU = lu_factor(I - dt*M)
        for n in range(Nt):
            coef = lu_solve(LU, coef + dt*np.exp(-(n + 1)*dt)*S0)
    else:
        LU = lu_factor(I - 0.5*dt*M)
        R = I + 0.5*dt*M
        for n in range(Nt):
            coef = lu_solve(LU, R @ coef + 0.5*dt*(np.exp(-n*dt) + np.exp(-(n + 1)*dt))*S0)
    return coef
