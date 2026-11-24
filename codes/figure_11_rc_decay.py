# RC decay towards equilibrium.

import sys
sys.path.append('..')
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.linalg import lu_factor, lu_solve
from common import f_kappa
from rc_common import calcul_coef, TB_matrix, recover_fun_RC, matrix_penta


## Functions ##

def fit_log_model(t, a, b, q):
    return -q*np.log(a + b*t)


def fit_model(t, a, b, q):
    return (a + b*t)**(-q)


# Parameters
N = 32
kappa = 3
u = 2

Nv = 1012
vmax = 100
V = np.linspace(-vmax, vmax, Nv+1)
Nq = 256

Nt = 3000
tmax = 30
dt = tmax/Nt
T = np.linspace(0, tmax, Nt+1)

F_0 = lambda v: f_kappa(v - u, kappa) + f_kappa(v + u, kappa)
mass_init = 2
F_0_norm = lambda v: F_0(v)/mass_init
f = calcul_coef(N, F_0_norm, kappa, Nq)

Npar = N//2
TB_mat = TB_matrix(Npar, V, kappa)
M = matrix_penta(Npar, kappa)
L_rhs = np.eye(Npar+1) + 0.5*dt*M
L_lhs = np.eye(Npar+1) - 0.5*dt*M
LU = lu_factor(L_lhs)

feq = f_kappa(V, kappa)
feq /= np.trapezoid(feq, V)

tabnorm = []
for i in range(1, Nt+1):
    f = lu_solve(LU, L_rhs @ f)
    f_recons = recover_fun_RC(TB_mat, f, V, kappa)
    tabnorm.append(np.sqrt(np.trapezoid((f_recons - feq)**2/feq, V)))

# Fit (a + b t)^(-q) on [0, 28]
T = T[1:]
tabnorm = np.array(tabnorm)
mask = T <= 28
params, _ = curve_fit(fit_log_model, T[mask], np.log(tabnorm[mask]), p0=[1, 0.05, 1],
                      bounds=([1e-14]*3, [np.inf]*3), maxfev=100000)
a_fit, b_fit, q_fit = params
fit_curve = fit_model(T, a_fit, b_fit, q_fit)
print('fit: a, b, q =', a_fit, b_fit, q_fit)

plt.figure(figsize=(8, 5))
plt.loglog(T, tabnorm, 'r--', linewidth=2, label=fr'RC, $N={N}$')
plt.loglog(T, fit_curve, 'k:', linewidth=2.5, label=fr'$(a+bt)^{{-q}}, q={q_fit:.2e}$')
plt.xlabel(r'$t$')
plt.ylabel(r'$||f-f_\infty||_{f_\kappa^{-1}}$')
plt.legend()
plt.title('Relaxation to equilibrium RC')
plt.tight_layout()
plt.show()
