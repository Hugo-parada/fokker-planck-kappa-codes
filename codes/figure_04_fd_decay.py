# FD decay for different velocity intervals.

import sys
sys.path.append('..')
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.linalg import lu_factor, lu_solve
from scipy import stats
from common import f_kappa_regularized
from fd_common import fd_time_matrices


## Functions ##

def fit_log_model(t, aa, bb, pp):
    return -pp*np.log(aa + bb*t)


def fit_model(t, aa, bb, pp):
    return (aa + bb*t)**(-pp)


# Parameters
a = 0
kappa = 3
u = 2
dev = 0.5

Nv_1 = 500
vmax_1 = 15
v_1 = np.linspace(-vmax_1, vmax_1, Nv_1+1)

Nv_2 = 1000
vmax_2 = 30
v_2 = np.linspace(-vmax_2, vmax_2, Nv_2+1)

Nv_3 = 1500
vmax_3 = 60
v_3 = np.linspace(-vmax_3, vmax_3, Nv_3+1)

Nt = 2000
tmax = 30
dt = tmax/Nt
tt = np.linspace(0, tmax, Nt+1)

# Initial data
fini_func_raw = lambda v: f_kappa_regularized(v - u, kappa, 0) + f_kappa_regularized(v + u, kappa, 0)

mass_1 = np.trapezoid(fini_func_raw(v_1), v_1)
fini_1 = fini_func_raw(v_1)/mass_1

mass_2 = np.trapezoid(fini_func_raw(v_2), v_2)
fini_2 = fini_func_raw(v_2)/mass_2

mass_3 = np.trapezoid(fini_func_raw(v_3), v_3)
fini_3 = fini_func_raw(v_3)/mass_3

feq_1 = f_kappa_regularized(v_1, kappa, 0)
feq_2 = f_kappa_regularized(v_2, kappa, 0)
feq_3 = f_kappa_regularized(v_3, kappa, 0)

# Matrices
f_1 = fini_1.copy()
fnew_1 = fini_1.copy()
tabmass_1, tabl2norm_1 = [], []
mat_imp_1, _, _ = fd_time_matrices(v_1, dt, kappa, a)
LU_imp_1 = lu_factor(mat_imp_1)

f_2 = fini_2.copy()
fnew_2 = fini_2.copy()
tabmass_2, tabl2norm_2 = [], []
mat_imp_2, _, _ = fd_time_matrices(v_2, dt, kappa, a)
LU_imp_2 = lu_factor(mat_imp_2)

f_3 = fini_3.copy()
fnew_3 = fini_3.copy()
tabmass_3, tabl2norm_3 = [], []
mat_imp_3, _, _ = fd_time_matrices(v_3, dt, kappa, a)
LU_imp_3 = lu_factor(mat_imp_3)

# Time loop
for l in range(1, Nt+1):
    fnew_1[1:Nv_1] = lu_solve(LU_imp_1, f_1[1:Nv_1])
    fnew_1[0] = 0
    fnew_1[Nv_1] = 0
    f_1 = fnew_1.copy()

    fnew_2[1:Nv_2] = lu_solve(LU_imp_2, f_2[1:Nv_2])
    fnew_2[0] = 0
    fnew_2[Nv_2] = 0
    f_2 = fnew_2.copy()

    fnew_3[1:Nv_3] = lu_solve(LU_imp_3, f_3[1:Nv_3])
    fnew_3[0] = 0
    fnew_3[Nv_3] = 0
    f_3 = fnew_3.copy()

    tabmass_1.append(np.trapezoid(f_1, v_1))
    tabl2norm_1.append(np.sqrt(np.trapezoid((f_1 - feq_1)**2/feq_1, v_1)))

    tabmass_2.append(np.trapezoid(f_2, v_2))
    tabl2norm_2.append(np.sqrt(np.trapezoid((f_2 - feq_2)**2/feq_2, v_2)))

    tabmass_3.append(np.trapezoid(f_3, v_3))
    tabl2norm_3.append(np.sqrt(np.trapezoid((f_3 - feq_3)**2/feq_3, v_3)))

# Fit (a + b t)^(-q) on [tmin, tmax_fit], v_max = 30
tt_cut = tt[1:]
tabl2norm_1 = np.array(tabl2norm_1)
tabl2norm_2 = np.array(tabl2norm_2)
tabl2norm_3 = np.array(tabl2norm_3)

tmin, tmax_fit = 3.4, 6.0
mask = (tt_cut >= tmin) & (tt_cut <= tmax_fit)
tt_interval = tt_cut[mask]
tabl2norm_2_interval = tabl2norm_2[mask]

slope_loglog = stats.linregress(np.log(tt_interval), np.log(tabl2norm_2_interval)).slope
params, cov = curve_fit(fit_log_model, tt_interval, np.log(tabl2norm_2_interval), p0=[1, 0.05, -slope_loglog],
                        bounds=([1e-14, 1e-14, 1e-14], [np.inf, np.inf, np.inf]), maxfev=100000)
aa_fit, bb_fit, qq_fit = params
fit_curve = fit_model(tt_cut, aa_fit, bb_fit, qq_fit)
fit_label = fr"$(a+bt)^{{-q}}$, $q={qq_fit:.2e}$" "\n" fr"$a={aa_fit:.2e}$, $b={bb_fit:.2e}$"

print('slope loglog =', slope_loglog)
print('fit: a, b, q =', aa_fit, bb_fit, qq_fit)

# Relaxation
plt.figure(figsize=(8, 5))
plt.plot(tt_cut, tabl2norm_2, 'r', linewidth=2, label=r'$v_{\max}=30$')
plt.plot(tt_cut, fit_curve, 'k:', linewidth=2.5, label=fit_label)
plt.xlabel(r'$t$')
plt.xlim(0, 10)
plt.ylabel(r'$||f - f_\infty||_{f_{\kappa}^{-1}}$')
plt.ylim(0, 1.3)
plt.legend()
plt.title(r'Error-plots in $L^{2}_{f_{\kappa}^{-1}}$')
plt.show()

# Log-log scale
plt.figure(figsize=(8, 5))
plt.loglog(tt_cut, tabl2norm_2, 'r--', linewidth=2, label=r'$v_{max}=30$')
plt.loglog(tt_cut, tabl2norm_3, 'b', linewidth=2, label=r'$v_{max}=60$')
plt.loglog(tt_cut, fit_curve, 'k:', linewidth=2.5, label=fit_label)
plt.xlabel(r'$t$')
plt.ylabel(r'$||f - f_\infty||_{f_{\kappa}^{-1}}$')
plt.legend()
plt.title('Error-plots in loglog scale')
plt.show()
