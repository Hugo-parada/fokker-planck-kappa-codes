# GS reconstruction of the initial data.

import sys
sys.path.append('..')
import numpy as np
import matplotlib.pyplot as plt
from common import f_kappa_regularized
from gs_common import sigma_beta, poly_ortho, project, recover_fun_GS

# Parameters
a = 0.001
kappa = 31
Nlist = [8, 10, 12, 16, 20, 24]

dev = 0.5
u = 2

vmax = 15
Nv = 512
V = np.linspace(-vmax, vmax, Nv+1)

fini_func_raw = lambda v: f_kappa_regularized(v - u, kappa, 0) + f_kappa_regularized(v + u, kappa, 0)
mass = np.trapezoid(fini_func_raw(V), V)
fini_func = lambda v: fini_func_raw(v)/mass
plt.plot(V, fini_func(V), color='black', label=r'$f_{in}(v)$', linewidth=2.2)

plot_styles = {
    8: dict(color='#1f77b4', linestyle='-.', marker='o', markevery=40, markersize=5, markerfacecolor='white'),
    16: dict(color='#ff7f0e', linestyle='--', marker='s', markevery=44, markersize=5, markerfacecolor='white'),
    24: dict(color='#2ca02c', linestyle=':', marker='^', markevery=48, markersize=5.5, markerfacecolor='white'),
}

error = []
for N in Nlist:
    sigma, beta = sigma_beta(2*N, kappa, a)
    P = poly_ortho(2*N, beta)
    Poly_proc = P[:N+1]
    f0 = project(Poly_proc, sigma, fini_func)
    f_recon = recover_fun_GS(f0, Poly_proc, V, kappa, a)
    if N in plot_styles:
        plt.plot(V, f_recon, label=f'N={N}', linewidth=2, **plot_styles[N])
    diff = f_recon - fini_func(V)
    error.append(np.sqrt(np.trapezoid(diff**2, V)))

plt.xlabel(r'$v$')
plt.ylabel(r'$f_{recon}(v)$')
plt.xlim(-10, 10)
plt.title('Reconstruction of initial condition GS')
plt.legend()
plt.show()

plt.figure()
plt.plot(Nlist, error, 'o-', color='red', markerfacecolor='white', linewidth=2, label='Error')
plt.xticks(Nlist)
plt.xlabel('N')
plt.ylabel(r'$||f_{recon} - f_{in}||_{L^{2}_{v}}$')
plt.title('Reconstruction error for different N, GS')
plt.legend()
plt.show()
print(error)
