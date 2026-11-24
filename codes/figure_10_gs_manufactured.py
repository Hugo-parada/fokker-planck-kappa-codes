# GS: manufactured solution.

import sys
sys.path.append('..')
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from common import cbar, f_exact, source
from gs_common import sigma_beta, poly_ortho, project, theta_psi, recover_fun_GS, evolve_GS

# Parameters
kappa = 31
a = 0.001
eps = 0.1
t_star = 2
N_list = [8, 10, 16]
Nt_list = np.array([50, 150, 200, 250, 300, 350, 400, 450, 500])

vmax = 15
Nv = 512
V = np.linspace(-vmax, vmax, Nv+1)
Vq = np.linspace(-80, 80, 20001)

c0 = cbar(kappa, a, Vq)
fex = f_exact(t_star, V, kappa, a, eps, c0)

for N in N_list:
    sigma, beta = sigma_beta(2*N, kappa, a)
    P = poly_ortho(2*N, beta)
    Poly_proc = P[:N+1]
    theta = theta_psi(P, beta, sigma, N, kappa, a)
    GAM_inv = np.diag(1/np.diag(sigma[:N+1]))
    A = GAM_inv @ theta[:N+1, :N+1]
    alpha0 = project(Poly_proc, sigma, lambda v: f_exact(0, v, kappa, a, eps, c0))
    S0 = project(Poly_proc, sigma, lambda v: source(v, kappa, a, eps, c0))
    err_IE = []
    err_CN = []
    for Nt in Nt_list:
        dt = t_star/Nt
        fnum = recover_fun_GS(evolve_GS(alpha0, A, S0, dt, Nt, 'IE'), Poly_proc, V, kappa, a)
        err_IE.append(np.sqrt(np.trapezoid((fnum - fex)**2, V)))
        fnum = recover_fun_GS(evolve_GS(alpha0, A, S0, dt, Nt, 'CN'), Poly_proc, V, kappa, a)
        err_CN.append(np.sqrt(np.trapezoid((fnum - fex)**2, V)))
    slope_IE = stats.linregress(np.log(t_star/Nt_list), np.log(err_IE)).slope
    slope_CN = stats.linregress(np.log(t_star/Nt_list), np.log(err_CN)).slope
    plt.loglog(t_star/Nt_list, err_IE, 'o--', label=fr'IE, $N={N}$, slope={slope_IE:.2f}')
    plt.loglog(t_star/Nt_list, err_CN, 's-', label=fr'CN, $N={N}$, slope={slope_CN:.2f}')

plt.xlabel(r'$\Delta t$')
plt.ylabel(r'$||f_{ex}-f_{num}||_{L^2_v}$')
plt.title(r'Manufactured solution, GS, $\kappa=31$, $t^*=2$')
plt.legend()
plt.tight_layout()
plt.show()
