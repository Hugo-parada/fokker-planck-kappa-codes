# GS decay towards equilibrium.

import sys
sys.path.append('..')
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from common import f_kappa_regularized
from gs_common import sigma_beta, poly_ortho, project, theta_psi, recover_fun_GS

# Parameters
kappa = 31
a = 0.001
N = 10
u = 2

vmax = 30
Nv = 3000
V = np.linspace(-vmax, vmax, Nv+1)

Nt = 3000
tmax = 30
dt = tmax/Nt
T = np.linspace(0, tmax, Nt+1)

sigma, beta = sigma_beta(2*N, kappa, a)
P = poly_ortho(2*N, beta)
Poly_proc = P[:N+1]
theta = theta_psi(P, beta, sigma, N, kappa, a)
GAM_inv = np.diag(1/np.diag(sigma[:N+1]))
A = GAM_inv @ theta[:N+1, :N+1]

fini_func_raw = lambda v: f_kappa_regularized(v - u, kappa, 0) + f_kappa_regularized(v + u, kappa, 0)
# Mass normalization
Vq = np.linspace(-100, 100, 40001)
mass = np.trapezoid(fini_func_raw(Vq), Vq)
fini_func = lambda v: fini_func_raw(v)/mass
alpha = project(Poly_proc, sigma, fini_func)
L = np.eye(N+1) + dt*A

feq = f_kappa_regularized(V, kappa, a)
feq /= np.trapezoid(feq, V)

tabnorm = []
for n in range(1, Nt+1):
    alpha = np.linalg.solve(L, alpha)
    f = recover_fun_GS(alpha, Poly_proc, V, kappa, a)
    tabnorm.append(np.sqrt(np.trapezoid((f - feq)**2/feq, V)))

# Fit C exp(-lambda t) on [5, 20]
T = T[1:]
tabnorm = np.array(tabnorm)
mask = (T >= 5) & (T <= 20)
slope, intercept, r, _, _ = stats.linregress(T[mask], np.log(tabnorm[mask]))
lambda_fit = -slope
exp_fit = np.exp(intercept + slope*T[mask])
print('lambda fit =', lambda_fit, 'R2 =', r**2)

plt.figure(figsize=(8, 5))
plt.semilogy(T, tabnorm, 'r--', linewidth=2, label=fr'GS, $N={N}$')
plt.semilogy(T[mask], exp_fit, 'k:', linewidth=2.5, label=fr'$Ce^{{-\lambda t}}, \lambda={lambda_fit:.2e}$')
plt.xlabel(r'$t$')
plt.ylabel(r'$||f-f_\infty||_{f_{\kappa,a}^{-1}}$')
plt.title('Relaxation to equilibrium GS')
plt.legend()
plt.tight_layout()
plt.show()
