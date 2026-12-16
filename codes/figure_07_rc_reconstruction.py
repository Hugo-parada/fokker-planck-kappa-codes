# RC reconstruction of the initial data.

import sys
sys.path.append('..')
import numpy as np
import matplotlib.pyplot as plt
from common import f_kappa
from rc_common import calcul_coef, TB_matrix, recover_fun_RC
#import pentapy as pp

# Parameters
kappa = 3
Nlist = [8, 10, 12, 16, 20, 24]
u = 2
sigma = 0.5

Nv = 512
vmax = 15
V = np.linspace(-vmax, vmax, Nv+1)

F_0 = lambda v: f_kappa(v - u, kappa) + f_kappa(v + u, kappa)
mass_init = 2
F_0_norm = lambda v: F_0(v)/mass_init
plt.plot(V, F_0_norm(V), color='black', label=r'$f_{in}(v)$', linewidth=2.2)

plot_styles = {
    8: dict(color='#1f77b4', linestyle='-.', marker='o', markevery=40, markersize=5, markerfacecolor='white'),
    16: dict(color='#ff7f0e', linestyle='--', marker='s', markevery=44, markersize=5, markerfacecolor='white'),
    24: dict(color='#2ca02c', linestyle=':', marker='^', markevery=48, markersize=5.5, markerfacecolor='white'),
}

error = []
for N in Nlist:
    f_0 = calcul_coef(N, F_0_norm, kappa)
    TB_mat = TB_matrix(N//2, V, kappa)
    f0_recons = recover_fun_RC(TB_mat, f_0, V, kappa)
    if N in plot_styles:
        plt.plot(V, f0_recons, label=f'N={N}', linewidth=2, **plot_styles[N])
    diff = f0_recons - F_0_norm(V)
    error.append(np.sqrt(np.trapezoid(diff**2, V)))

plt.xlabel(r'$v$')
plt.xlim(-10, 10)
plt.ylabel(r'$f_{recon}(v)$')
plt.title('Reconstruction of initial condition RC')
plt.legend()
plt.show()

plt.figure()
plt.plot(Nlist, error, 'o-', color='red', markerfacecolor='white', linewidth=2, label='Error')
plt.xlabel('N')
plt.ylabel(r'$||f_{recon} - f_{in}||_{L^{2}_{v}}$')
plt.title('Reconstruction error for different N, RC')
plt.legend()
plt.show()
print(error)
