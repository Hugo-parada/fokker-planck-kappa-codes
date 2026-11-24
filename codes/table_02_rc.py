# RC errors and computation time, manufactured solution.

import sys
sys.path.append('..')
import numpy as np
from time import perf_counter, process_time
from common import f_exact, source
from rc_common import calcul_coef, TB_matrix, recover_fun_RC, matrix_penta, mass_RC, evolve_RC


## Functions ##

def error_timeRC(N, kappa, eps, t_star, Nt, vmax, Nv, Nq):
    t0 = perf_counter()
    t1 = process_time()

    dt = t_star/Nt
    V = np.linspace(-vmax, vmax, Nv+1)
    c0 = 1/kappa - 1
    f_ex_final = f_exact(t_star, V, kappa, 0, eps, c0)

    Npar = N//2
    TB_mat = TB_matrix(Npar, V, kappa)
    f0_coef = calcul_coef(N, lambda v: f_exact(0, v, kappa, 0, eps, c0), kappa, Nq)
    source_coef = calcul_coef(N, lambda v: source(v, kappa, 0, eps, c0), kappa, Nq)
    M = matrix_penta(Npar, kappa)
    f_coef = evolve_RC(f0_coef, M, source_coef, dt, Nt, 'IE')
    f_num = recover_fun_RC(TB_mat, f_coef, V, kappa)

    error_mass = abs(mass_RC(f_coef, kappa) - 1)
    error_exact = np.sqrt(np.trapezoid((f_num - f_ex_final)**2, V))
    return error_mass, error_exact, perf_counter() - t0, process_time() - t1


# Parameters
eps = 0.1
t_star = 10
Nt = 1000          # dt = 0.01
kappa = 3
vmax = 25
Nv = 10000
Nq = 256

# N = 8
N = 10

error_mass, error_exact, comp_time, cpu_time = error_timeRC(N, kappa, eps, t_star, Nt, vmax, Nv, Nq)

print(f'kappa = {kappa}, eps = {eps}')
print(f'N = {N}, Nt = {Nt}, dt = {t_star/Nt}, t = {t_star}')
print(f'vmax = {vmax}, Nv = {Nv}, Nq = {Nq}')
print(f'error_mass = {error_mass}')
print(f'error_exact = {error_exact}')
print(f'comp_time = {comp_time}')
print(f'cpu_time = {cpu_time}')
