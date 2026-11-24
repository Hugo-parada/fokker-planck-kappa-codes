# GS errors and computation time, manufactured solution.

import sys
sys.path.append('..')
import numpy as np
from time import perf_counter, process_time
from common import cbar, f_exact, source
from gs_common import sigma_beta, poly_ortho, project, theta_psi, recover_fun_GS, evolve_GS


## Functions ##

def error_timeGS(N, kappa, a, eps, t_star, Nt, vmax, Nv, vmax_quad, Nv_quad):
    t0 = perf_counter()
    t1 = process_time()

    dt = t_star/Nt
    V = np.linspace(-vmax, vmax, Nv+1)
    Vq = np.linspace(-vmax_quad, vmax_quad, Nv_quad+1)
    c0 = cbar(kappa, a, Vq)
    f_ex_final = f_exact(t_star, V, kappa, a, eps, c0)

    sigma, beta = sigma_beta(2*N, kappa, a)
    P = poly_ortho(2*N, beta)
    Poly_proc = P[:N+1]
    theta = theta_psi(P, beta, sigma, N, kappa, a)
    GAM_inv = np.diag(1/np.diag(sigma[:N+1]))
    A = GAM_inv @ theta[:N+1, :N+1]

    alpha0 = project(Poly_proc, sigma, lambda v: f_exact(0, v, kappa, a, eps, c0))
    source_coef = project(Poly_proc, sigma, lambda v: source(v, kappa, a, eps, c0))
    alpha = evolve_GS(alpha0, A, source_coef, dt, Nt, 'IE')
    f_num = recover_fun_GS(alpha, Poly_proc, V, kappa, a)

    error_mass = abs(np.trapezoid(f_num, V) - np.trapezoid(f_ex_final, V))
    error_exact = np.sqrt(np.trapezoid((f_num - f_ex_final)**2, V))
    return error_mass, error_exact, perf_counter() - t0, process_time() - t1


# Parameters
eps = 0.1
t_star = 10
Nt = 1000          # dt = 0.01
kappa = 31
a = 0.001
vmax = 25
Nv = 10000
vmax_quad = 80
Nv_quad = 20000

# N = 6
N = 8

error_mass, error_exact, comp_time, cpu_time = error_timeGS(N, kappa, a, eps, t_star, Nt, vmax, Nv, vmax_quad, Nv_quad)

print(f'kappa = {kappa}, a = {a}, eps = {eps}')
print(f'N = {N}, Nt = {Nt}, dt = {t_star/Nt}, t = {t_star}')
print(f'error_mass = {error_mass}')
print(f'error_exact = {error_exact}')
print(f'comp_time = {comp_time}')
print(f'cpu_time = {cpu_time}')
