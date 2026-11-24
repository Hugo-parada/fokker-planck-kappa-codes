# GS coefficients as functions of time.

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

tmax = 20
Nt = 2000
dt = tmax/Nt
T = np.linspace(0, tmax, Nt+1)

GAM_inv = np.diag(1/np.diag(sigma[:N+1]))
L = np.eye(N+1) + dt*GAM_inv @ theta[:N+1, :N+1]

f = f0.copy()
alpha_0, alpha_1, alpha_2, alpha_3, alpha_4 = [], [], [], [], []

for i in range(1, Nt+1):
    f = np.linalg.solve(L, f)
    alpha_0.append(f[0])
    alpha_1.append(f[1])
    alpha_2.append(f[2])
    alpha_3.append(f[3])
    alpha_4.append(f[4])

plt.figure()
plt.plot(T[1:], alpha_0, 'r', label=r'$\alpha_0$', linestyle='-', linewidth=2)
plt.plot(T[1:], alpha_1, 'b', label=r'$\alpha_1$', linestyle='--', linewidth=2)
plt.plot(T[1:], alpha_2, 'g', label=r'$\alpha_2$', linestyle=':', linewidth=2)
plt.plot(T[1:], alpha_3, color='purple', label=r'$\alpha_3$', linestyle='-.', linewidth=2)
plt.plot(T[1:], alpha_4, color='cyan', label=r'$\alpha_4$', linestyle='-', linewidth=2)
plt.axhline(0, color='black', linewidth=1)
plt.xlabel(r'$t$')
plt.ylabel(r'$\alpha_k(t)$')
plt.legend()
plt.title('Time evolution of coefficients for GS')
plt.show()

print(alpha_0[-1])
