# RC, GS and FD solution profiles, kappa=3 and kappa=31.

import sys
sys.path.append('..')
import pickle
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import lu_factor, lu_solve
from common import f_kappa
from fd_common import fd_time_matrices, two_bump_initial
from rc_common import calcul_coef, TB_matrix, recover_fun_RC, matrix_penta
from gs_common import sigma_beta, poly_ortho, theta_psi, recover_fun_GS

# Parameters
N = 10
a_GS = 0.001
u = 2

Nv = 500
vmax = 15
V = np.linspace(-vmax, vmax, Nv+1)

Nt = 100
tmax = 10
dt = tmax/Nt

for kappa, ref_file in [(3, 'reference_kappa3.pkl'), (31, 'reference_kappa31.pkl')]:
    # FD-CN reference solution
    with open(ref_file, 'rb') as file:
        ref_data = pickle.load(file)
    v_ref = ref_data['v']
    snapshots_ref = ref_data['snapshots']

    # Initial data
    fini_func_raw = lambda v: f_kappa(v - u, kappa) + f_kappa(v + u, kappa)
    mass_init = 2
    fini_func = lambda v: fini_func_raw(v)/mass_init

    # RC
    Npar = N//2
    TB_mat = TB_matrix(Npar, V, kappa)
    f_RC = calcul_coef(N, fini_func, kappa)
    M = matrix_penta(Npar, kappa)
    L_RC = np.eye(Npar+1) - dt*M

    # GS, projection on [-vmax, vmax]
    sigma, beta = sigma_beta(2*N, kappa, a_GS)
    P = poly_ortho(2*N, beta)
    Poly_proc = P[:N+1]
    f_GS = np.array([np.trapezoid(fini_func(V)*p(V), V)/sigma[n, n] for n, p in enumerate(Poly_proc)])
    theta = theta_psi(P, beta, sigma, N, kappa, a_GS)
    GAM_inv = np.diag(1/np.diag(sigma[:N+1]))
    L_GS = np.eye(N+1) + dt*GAM_inv @ theta[:N+1, :N+1]

    # FD, Crank-Nicolson
    _, CN_lhs, CN_rhs = fd_time_matrices(V, dt, kappa, 0)
    LU_CN = lu_factor(CN_lhs)
    f_FD = two_bump_initial(V, kappa, u)

    for n in range(1, Nt+1):
        f_RC = np.linalg.solve(L_RC, f_RC)
        f_GS = np.linalg.solve(L_GS, f_GS)
        f_FD[1:Nv] = lu_solve(LU_CN, CN_rhs @ f_FD[1:Nv])
        f_FD[0] = 0
        f_FD[Nv] = 0

        if n == 2*(Nt/100) or n == 20*(Nt/100):
            t = round(n*dt, 1)
            f_ref = np.interp(V, v_ref, snapshots_ref[t])
            plt.figure()
            plt.plot(V, f_ref, color='black', linewidth=2.8, label=r'$f_{ref}$')
            plt.plot(V, recover_fun_RC(TB_mat, f_RC, V, kappa), '--', color='tab:blue', linewidth=2.2, label='RC')
            plt.plot(V, recover_fun_GS(f_GS, Poly_proc, V, kappa, a_GS), ':', color='tab:orange', linewidth=2.6,
                     label=r'GS ($a=10^{-3}$)')
            plt.plot(V, f_FD, 'o', color='tab:green', markerfacecolor='none', markersize=3, markevery=8, label='FD')
            plt.xlim(-10, 10)
            plt.xlabel('v')
            plt.ylabel('f(t,v)')
            plt.title(fr'$\kappa={kappa}$, $t={t}$')
            plt.legend()
            plt.tight_layout()
            plt.show()
