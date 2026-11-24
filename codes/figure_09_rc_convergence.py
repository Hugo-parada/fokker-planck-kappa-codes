# RC convergence against the FD reference.

## Plot error
## t=0.2, 2, 10
## kappa=3 RC

import sys
sys.path.append('..')
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from numpy import linalg as LA
from scipy.interpolate import interp1d
import pickle
from common import f_kappa
from rc_common import calcul_coef, TB_matrix, recover_fun_RC, matrix_penta


## Functions ##

def slope_loglog(dt, err):
    return stats.linregress(np.log(dt), np.log(err)).slope


# FD-CN reference solution
with open('reference_kappa3.pkl', 'rb') as file:
    ref_data = pickle.load(file)

v_ref = ref_data['v']
snapshots_ref = ref_data['snapshots']

### Parameters ###
N = np.array([8, 10, 16])
a = 0
kappa = 3

Nv = 10000
vmax = 15
dv = 2*vmax/Nv
V = np.linspace(-vmax, vmax, Nv+1)

# Initial data
u = 2
dev = 0.5
fini_func_raw = lambda v: f_kappa(v - u, kappa) + f_kappa(v + u, kappa)
mass_init = 2
fini_func = lambda v: fini_func_raw(v)/mass_init
feq = f_kappa(V, kappa)

# Reference on the RC grid
fref_02 = interp1d(v_ref, snapshots_ref[0.2], kind='cubic', fill_value=0, bounds_error=False)(V)
fref_2 = interp1d(v_ref, snapshots_ref[2.0], kind='cubic', fill_value=0, bounds_error=False)(V)
fref_10 = interp1d(v_ref, snapshots_ref[10.0], kind='cubic', fill_value=0, bounds_error=False)(V)

# Projection
Npar = N//2

TB_mat_8 = TB_matrix(Npar[0], V, kappa)
f0_RC8 = calcul_coef(N[0], fini_func, kappa)
M_8 = matrix_penta(Npar[0], kappa)
errorRC8_t02, errorRC8_t2, errorRC8_t10 = [], [], []

TB_mat_10 = TB_matrix(Npar[1], V, kappa)
f0_RC10 = calcul_coef(N[1], fini_func, kappa)
M_10 = matrix_penta(Npar[1], kappa)
errorRC10_t02, errorRC10_t2, errorRC10_t10 = [], [], []

TB_mat_16 = TB_matrix(Npar[2], V, kappa)
f0_RC16 = calcul_coef(N[2], fini_func, kappa)
M_16 = matrix_penta(Npar[2], kappa)
errorRC16_t02, errorRC16_t2, errorRC16_t10 = [], [], []

Nt_list = np.array([50, 100, 200, 400, 800, 1600])
tmax = 10
dt_list = tmax/Nt_list
for Nt in Nt_list:
    dt = tmax/Nt

    fRC_8 = f0_RC8.copy()
    L_RC8 = np.eye(Npar[0]+1) - dt*M_8

    fRC_10 = f0_RC10.copy()
    L_RC10 = np.eye(Npar[1]+1) - dt*M_10

    fRC_16 = f0_RC16.copy()
    L_RC16 = np.eye(Npar[2]+1) - dt*M_16

    for i in range(1, Nt+1):
        fRC_8 = LA.solve(L_RC8, fRC_8)
        fRC_10 = LA.solve(L_RC10, fRC_10)
        fRC_16 = LA.solve(L_RC16, fRC_16)

        if i == 2*(Nt/100):
            f_reconsRC8 = recover_fun_RC(TB_mat_8, fRC_8, V, kappa)
            f_reconsRC10 = recover_fun_RC(TB_mat_10, fRC_10, V, kappa)
            f_reconsRC16 = recover_fun_RC(TB_mat_16, fRC_16, V, kappa)
            errorRC8_t02.append(np.sqrt(np.trapezoid((f_reconsRC8 - fref_02)**2/feq, V)))
            errorRC10_t02.append(np.sqrt(np.trapezoid((f_reconsRC10 - fref_02)**2/feq, V)))
            errorRC16_t02.append(np.sqrt(np.trapezoid((f_reconsRC16 - fref_02)**2/feq, V)))

        if i == 20*(Nt/100):
            f_reconsRC8 = recover_fun_RC(TB_mat_8, fRC_8, V, kappa)
            f_reconsRC10 = recover_fun_RC(TB_mat_10, fRC_10, V, kappa)
            f_reconsRC16 = recover_fun_RC(TB_mat_16, fRC_16, V, kappa)
            errorRC8_t2.append(np.sqrt(np.trapezoid((f_reconsRC8 - fref_2)**2/feq, V)))
            errorRC10_t2.append(np.sqrt(np.trapezoid((f_reconsRC10 - fref_2)**2/feq, V)))
            errorRC16_t2.append(np.sqrt(np.trapezoid((f_reconsRC16 - fref_2)**2/feq, V)))

    f_reconsRC8 = recover_fun_RC(TB_mat_8, fRC_8, V, kappa)
    f_reconsRC10 = recover_fun_RC(TB_mat_10, fRC_10, V, kappa)
    f_reconsRC16 = recover_fun_RC(TB_mat_16, fRC_16, V, kappa)
    errorRC8_t10.append(np.sqrt(np.trapezoid((f_reconsRC8 - fref_10)**2/feq, V)))
    errorRC10_t10.append(np.sqrt(np.trapezoid((f_reconsRC10 - fref_10)**2/feq, V)))
    errorRC16_t10.append(np.sqrt(np.trapezoid((f_reconsRC16 - fref_10)**2/feq, V)))

# Plot error
plot_sets = [
    ('0.2', np.array(errorRC8_t02), np.array(errorRC10_t02), np.array(errorRC16_t02)),
    ('2', np.array(errorRC8_t2), np.array(errorRC10_t2), np.array(errorRC16_t2)),
    ('10', np.array(errorRC8_t10), np.array(errorRC10_t10), np.array(errorRC16_t10)),
]

for t_label, e8, e10, e16 in plot_sets:
    plt.figure()
    plt.loglog(dt_list, e8, 'o-', color='#1f77b4', linewidth=2, label=f'N=8, slope={slope_loglog(dt_list, e8):.2f}')
    plt.loglog(dt_list, e10, 's-', color='#ff7f0e', linewidth=2, label=f'N=10, slope={slope_loglog(dt_list, e10):.2f}')
    plt.loglog(dt_list, e16, '^-', color='#2ca02c', linewidth=2, label=f'N=16, slope={slope_loglog(dt_list, e16):.2f}')
    plt.xlabel('dt')
    plt.ylabel(r'Weighted $L^2$ error')
    plt.title(fr'RC (Euler) vs FD reference, $\kappa=3$, t={t_label}')
    plt.grid(True, which='both', linestyle='--', alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.show()
