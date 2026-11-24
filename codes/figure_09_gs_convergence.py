# GS convergence against the FD reference.

## Plot error
## t=0.2, 2, 10
## kappa=31 GS

import sys
sys.path.append('..')
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from numpy import linalg as LA
from scipy.interpolate import interp1d
import pickle
from common import f_kappa_regularized
from gs_common import sigma_beta, poly_ortho, project, theta_psi, recover_fun_GS


## Functions ##

def slope_loglog(dt, err):
    return stats.linregress(np.log(dt), np.log(err)).slope


# Local orders between consecutive dt
def local_orders(dt, err):
    order = np.argsort(dt)[::-1]
    dt = dt[order]
    err = err[order]
    dt_mid = np.sqrt(dt[:-1]*dt[1:])
    p_loc = np.log(err[:-1]/err[1:])/np.log(dt[:-1]/dt[1:])
    return dt_mid, p_loc


# FD-CN reference solution
with open('reference_kappa31_regularized.pkl', 'rb') as file:
    ref_data = pickle.load(file)

v_ref = ref_data['v']
snapshots_ref = ref_data['snapshots']

### Parameters ###
N = np.array([8, 10, 16])
a = ref_data['a']
kappa = ref_data['kappa']

Nv = 10000
vmax = 15
V = np.linspace(-vmax, vmax, Nv+1)

# Initial data
u = 2
dev = 0.5
fini_func_raw = lambda v: f_kappa_regularized(v - u, kappa, 0) + f_kappa_regularized(v + u, kappa, 0)
mass_init = 2
fini_func = lambda v: fini_func_raw(v)/mass_init
feq = f_kappa_regularized(V, kappa, a)

# Reference on the GS grid
fref_02 = interp1d(v_ref, snapshots_ref[0.2], kind='cubic', fill_value=0, bounds_error=False)(V)
fref_2 = interp1d(v_ref, snapshots_ref[2.0], kind='cubic', fill_value=0, bounds_error=False)(V)
fref_10 = interp1d(v_ref, snapshots_ref[10.0], kind='cubic', fill_value=0, bounds_error=False)(V)

# N=8
sigma8, beta8 = sigma_beta(2*N[0], kappa, a)
P8 = poly_ortho(2*N[0], beta8)
Poly_proc8 = P8[:N[0]+1]
f0_GS8 = project(Poly_proc8, sigma8, fini_func)
theta8 = theta_psi(P8, beta8, sigma8, N[0], kappa, a)
GAM_inv8 = np.diag(1/np.diag(sigma8[:N[0]+1]))
errorGS8_t02, errorGS8_t2, errorGS8_t10 = [], [], []

# N=10
sigma10, beta10 = sigma_beta(2*N[1], kappa, a)
P10 = poly_ortho(2*N[1], beta10)
Poly_proc10 = P10[:N[1]+1]
f0_GS10 = project(Poly_proc10, sigma10, fini_func)
theta10 = theta_psi(P10, beta10, sigma10, N[1], kappa, a)
GAM_inv10 = np.diag(1/np.diag(sigma10[:N[1]+1]))
errorGS10_t02, errorGS10_t2, errorGS10_t10 = [], [], []

# N=16
sigma16, beta16 = sigma_beta(2*N[2], kappa, a)
P16 = poly_ortho(2*N[2], beta16)
Poly_proc16 = P16[:N[2]+1]
f0_GS16 = project(Poly_proc16, sigma16, fini_func)
theta16 = theta_psi(P16, beta16, sigma16, N[2], kappa, a)
GAM_inv16 = np.diag(1/np.diag(sigma16[:N[2]+1]))
errorGS16_t02, errorGS16_t2, errorGS16_t10 = [], [], []

Nt_list = np.array([100, 200, 500, 1000, 2000, 2500, 3000, 3500, 4000])
tmax = 10
dt_list = tmax/Nt_list
for Nt in Nt_list:
    dt = tmax/Nt

    fGS_8 = f0_GS8.copy()
    L_GS8 = np.eye(N[0]+1) + dt*GAM_inv8 @ theta8[:N[0]+1, :N[0]+1]

    fGS_10 = f0_GS10.copy()
    L_GS10 = np.eye(N[1]+1) + dt*GAM_inv10 @ theta10[:N[1]+1, :N[1]+1]

    fGS_16 = f0_GS16.copy()
    L_GS16 = np.eye(N[2]+1) + dt*GAM_inv16 @ theta16[:N[2]+1, :N[2]+1]

    for i in range(1, Nt+1):
        fGS_8 = LA.solve(L_GS8, fGS_8)
        fGS_10 = LA.solve(L_GS10, fGS_10)
        fGS_16 = LA.solve(L_GS16, fGS_16)

        if i == 2*(Nt/100):
            f_reconsGS8 = recover_fun_GS(fGS_8, P8, V, kappa, a)
            f_reconsGS10 = recover_fun_GS(fGS_10, P10, V, kappa, a)
            f_reconsGS16 = recover_fun_GS(fGS_16, P16, V, kappa, a)
            errorGS8_t02.append(np.sqrt(np.trapezoid((f_reconsGS8 - fref_02)**2/feq, V)))
            errorGS10_t02.append(np.sqrt(np.trapezoid((f_reconsGS10 - fref_02)**2/feq, V)))
            errorGS16_t02.append(np.sqrt(np.trapezoid((f_reconsGS16 - fref_02)**2/feq, V)))

        if i == 20*(Nt/100):
            f_reconsGS8 = recover_fun_GS(fGS_8, P8, V, kappa, a)
            f_reconsGS10 = recover_fun_GS(fGS_10, P10, V, kappa, a)
            f_reconsGS16 = recover_fun_GS(fGS_16, P16, V, kappa, a)
            errorGS8_t2.append(np.sqrt(np.trapezoid((f_reconsGS8 - fref_2)**2/feq, V)))
            errorGS10_t2.append(np.sqrt(np.trapezoid((f_reconsGS10 - fref_2)**2/feq, V)))
            errorGS16_t2.append(np.sqrt(np.trapezoid((f_reconsGS16 - fref_2)**2/feq, V)))

    f_reconsGS8 = recover_fun_GS(fGS_8, P8, V, kappa, a)
    f_reconsGS10 = recover_fun_GS(fGS_10, P10, V, kappa, a)
    f_reconsGS16 = recover_fun_GS(fGS_16, P16, V, kappa, a)
    errorGS8_t10.append(np.sqrt(np.trapezoid((f_reconsGS8 - fref_10)**2/feq, V)))
    errorGS10_t10.append(np.sqrt(np.trapezoid((f_reconsGS10 - fref_10)**2/feq, V)))
    errorGS16_t10.append(np.sqrt(np.trapezoid((f_reconsGS16 - fref_10)**2/feq, V)))

# Plot error
plot_sets = [
    ('0.2', np.array(errorGS8_t02), np.array(errorGS10_t02), np.array(errorGS16_t02)),
    ('2', np.array(errorGS8_t2), np.array(errorGS10_t2), np.array(errorGS16_t2)),
    ('10', np.array(errorGS8_t10), np.array(errorGS10_t10), np.array(errorGS16_t10)),
]

for t_label, e8, e10, e16 in plot_sets:
    fig, (ax_err, ax_ord) = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, err, style in [('N=8', e8, 'r--'), ('N=10', e10, 'g-'), ('N=16', e16, 'b-.')]:
        ax_err.loglog(dt_list, err, style, linewidth=2, label=f'{name}, slope={slope_loglog(dt_list, err):.2f}')
        dt_mid, p_loc = local_orders(dt_list, err)
        ax_ord.semilogx(dt_mid, p_loc, style, marker='o', markersize=4, linewidth=1.8, label=name)

    ax_err.set_xlabel('dt')
    ax_err.set_ylabel('Error')
    ax_err.set_title('Error vs dt (log-log)')
    ax_err.grid(True, which='both', linestyle='--', alpha=0.6)
    ax_err.legend()

    ax_ord.axhline(1, color='0.35', linestyle=':', linewidth=1.5, label='order 1')
    ax_ord.set_xlabel('dt')
    ax_ord.set_ylabel('Local order')
    ax_ord.set_title('Local order between consecutive dt')
    ax_ord.grid(True, which='both', linestyle='--', alpha=0.6)
    ax_ord.legend()

    fig.suptitle(f'GS, kappa=31, t={t_label}')
    fig.tight_layout()
    plt.show()
