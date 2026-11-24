# RC: manufactured solution.

import sys
sys.path.append('..')
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from common import f_exact, source
from rc_common import calcul_coef, TB_matrix, recover_fun_RC, matrix_penta, evolve_RC

# Parameters
kappa = 3
a = 0
eps = 0.1
t_star = 2
N_list = [8, 10, 16]
Nt_list = np.array([50, 150, 200, 250, 300, 350, 400, 450, 500])

vmax = 50
Nv = 20000
V = np.linspace(-vmax, vmax, Nv+1)

c0 = 1/kappa - 1
fex = f_exact(t_star, V, kappa, a, eps, c0)

for N in N_list:
    TB_mat = TB_matrix(N//2, V, kappa)
    a0 = calcul_coef(N, lambda v: f_exact(0, v, kappa, a, eps, c0), kappa)
    S0 = calcul_coef(N, lambda v: source(v, kappa, a, eps, c0), kappa)
    M = matrix_penta(N//2, kappa)
    err_IE = []
    err_CN = []
    for Nt in Nt_list:
        dt = t_star/Nt
        fnum = recover_fun_RC(TB_mat, evolve_RC(a0, M, S0, dt, Nt, 'IE'), V, kappa)
        err_IE.append(np.sqrt(np.trapezoid((fnum - fex)**2, V)))
        fnum = recover_fun_RC(TB_mat, evolve_RC(a0, M, S0, dt, Nt, 'CN'), V, kappa)
        err_CN.append(np.sqrt(np.trapezoid((fnum - fex)**2, V)))
    slope_IE = stats.linregress(np.log(t_star/Nt_list), np.log(err_IE)).slope
    slope_CN = stats.linregress(np.log(t_star/Nt_list), np.log(err_CN)).slope
    plt.loglog(t_star/Nt_list, err_IE, 'o--', label=fr'IE, $N={N}$, slope={slope_IE:.2f}')
    plt.loglog(t_star/Nt_list, err_CN, 's-', label=fr'CN, $N={N}$, slope={slope_CN:.2f}')

plt.xlabel(r'$\Delta t$')
plt.ylabel(r'$||f_{ex}-f_{num}||_{L^2_v}$')
plt.title(r'Manufactured solution, RC, $\kappa=3$, $t^*=2$')
plt.legend()
plt.tight_layout()
plt.show()
