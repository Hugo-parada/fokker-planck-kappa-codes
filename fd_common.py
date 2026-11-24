# FD matrices and initial data.

import numpy as np
from common import f_kappa


## Functions ##

# Diagonals of the FD operator, zero boundary values
def fd_operator_diagonals(v, kappa, a):
    Nv = len(v) - 1
    lower = np.zeros(Nv - 2)
    diag = np.zeros(Nv - 1)
    upper = np.zeros(Nv - 2)
    for j in range(1, Nv):
        vp = 0.5*(v[j] + v[j+1])
        vm = 0.5*(v[j-1] + v[j])
        hp = v[j+1] - v[j]
        hm = v[j] - v[j-1]
        cell = vp - vm
        etap = a + 1/(1 + vp**2/(2*kappa))
        etam = a + 1/(1 + vm**2/(2*kappa))
        diag[j-1] = (etap*vp/2 - 1/hp - etam*vm/2 - 1/hm)/cell
        if j < Nv - 1:
            upper[j-1] = (etap*vp/2 + 1/hp)/cell
        if j > 1:
            lower[j-2] = (-etam*vm/2 + 1/hm)/cell
    return lower, diag, upper


def fd_operator_matrix(v, kappa, a):
    lower, diag, upper = fd_operator_diagonals(v, kappa, a)
    return np.diag(diag) + np.diag(upper, 1) + np.diag(lower, -1)


# Implicit Euler matrix, Crank-Nicolson left and right matrices
def fd_time_matrices(v, dt, kappa, a):
    A = fd_operator_matrix(v, kappa, a)
    I = np.eye(A.shape[0])
    return I - dt*A, I - 0.5*dt*A, I + 0.5*dt*A


# Two bumps, normalized on the grid v
def two_bump_initial(v, kappa, u):
    f = f_kappa(v - u, kappa) + f_kappa(v + u, kappa)
    return f/np.trapezoid(f, v)
