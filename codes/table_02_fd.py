# FD errors and computation time, manufactured solution.

import sys
sys.path.append('..')
import numpy as np
from scipy.linalg import lu_factor, lu_solve
from time import perf_counter, process_time
from common import cbar, f_exact, source
from fd_common import fd_time_matrices


## Functions ##

def error_timeFD(vmax, Nv, kappa, a, eps, t_star, Nt, vmax_quad, Nv_quad):
    t0 = perf_counter()
    t1 = process_time()

    v = np.linspace(-vmax, vmax, Nv+1)
    dt = t_star/Nt
    Vq = np.linspace(-vmax_quad, vmax_quad, Nv_quad+1)
    c0 = cbar(kappa, a, Vq)

    f = f_exact(0, v, kappa, a, eps, c0)
    f[0] = 0
    f[Nv] = 0
    fnew = f.copy()
    f_ex_final = f_exact(t_star, v, kappa, a, eps, c0)
    S0 = source(v, kappa, a, eps, c0)

    mat_imp, _, _ = fd_time_matrices(v, dt, kappa, a)
    LU = lu_factor(mat_imp)
    for l in range(1, Nt+1):
        fnew[1:Nv] = lu_solve(LU, f[1:Nv] + dt*np.exp(-l*dt)*S0[1:Nv])
        f = fnew.copy()

    error_mass = abs(np.trapezoid(f, v) - np.trapezoid(f_ex_final, v))
    error_exact = np.sqrt(np.trapezoid((f - f_ex_final)**2, v))
    return error_mass, error_exact, perf_counter() - t0, process_time() - t1


# Parameters
eps = 0.1
t_star = 10
Nt = 1000          # dt = 0.01
vmax = 25

# kappa=3, Nv=100
# kappa = 3; a = 0; Nv = 100; vmax_quad = 200; Nv_quad = 80000

# kappa=3, Nv=250
# kappa = 3; a = 0; Nv = 250; vmax_quad = 200; Nv_quad = 80000

# kappa=31, Nv=100
# kappa = 31; a = 0.001; Nv = 100; vmax_quad = 80; Nv_quad = 20000

# kappa=31, Nv=250
kappa = 31
a = 0.001
Nv = 250
vmax_quad = 80
Nv_quad = 20000

error_mass, error_exact, comp_time, cpu_time = error_timeFD(vmax, Nv, kappa, a, eps, t_star, Nt, vmax_quad, Nv_quad)

print(f'kappa = {kappa}, a = {a}, eps = {eps}')
print(f'Nv = {Nv}, Nt = {Nt}, dt = {t_star/Nt}, t = {t_star}')
print(f'error_mass = {error_mass}')
print(f'error_exact = {error_exact}')
print(f'comp_time = {comp_time}')
print(f'cpu_time = {cpu_time}')
