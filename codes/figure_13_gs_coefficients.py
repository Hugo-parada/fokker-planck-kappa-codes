# GS coefficients as functions of the mode index.

import sys
sys.path.append('..')
import numpy as np
import matplotlib.pyplot as plt
from common import f_kappa_regularized
from gs_common import sigma_beta, poly_ortho, project, theta_psi

# Parameters
a = 0.001
kappa = 31
N = 10

sigma, beta = sigma_beta(2*N, kappa, a)
P = poly_ortho(2*N, beta)

u = 2
fini_func_raw = lambda v: f_kappa_regularized(v - u, kappa, 0) + f_kappa_regularized(v + u, kappa, 0)

vmax = 15
Nv = 512
V = np.linspace(-vmax, vmax, Nv+1)
mass = np.trapezoid(fini_func_raw(V), V)
fini_func = lambda v: fini_func_raw(v)/mass

Poly_proc = P[:N+1]
f0 = project(Poly_proc, sigma, fini_func)
theta = theta_psi(P, beta, sigma, N, kappa, a)

tmax = 10
Nt = 100
dt = tmax/Nt
GAM_inv = np.diag(1/np.diag(sigma[:N+1]))
L = np.eye(N+1) + dt*GAM_inv @ theta[:N+1, :N+1]

f = f0.copy()
for i in range(1, Nt+1):
    f = np.linalg.solve(L, f)
    if i == 2*(Nt/100):
        coeff_02 = f.copy()
    if i == 20*(Nt/100):
        coeff_2 = f.copy()
coeff_10 = f.copy()

plt.figure()
indices = np.arange(0, N+1)
plt.plot(indices, abs(coeff_02), 'o-', color='red', label=r'$t=0.2$', linewidth=2)
plt.plot(indices, abs(coeff_2), 'o--', color='blue', label=r'$t=2$', linewidth=2)
plt.plot(indices, abs(coeff_10), 'o:', color='green', label=r'$t=10$', linewidth=2)
plt.xlabel(r'$k$')
plt.ylabel(r'$|\alpha_k|$')
plt.xticks(indices)
plt.title('Index dependence of coefficients for GS')
plt.legend()
plt.show()
