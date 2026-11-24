# FD evolution and mass.

import sys
sys.path.append('..')
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import lu_factor, lu_solve
from common import f_kappa_regularized
from fd_common import fd_time_matrices

# Parameters
a = 0
kappa = 3
u = 2
dev = 0.5

Nv = 500
vmax = 15
dv = 2*vmax/Nv
v = np.linspace(-vmax, vmax, Nv+1)

Nt = 2000
tmax = 30
dt = tmax/Nt
tt = np.linspace(0, tmax, Nt+1)

# Initial condition
fini_func_raw = lambda v: f_kappa_regularized(v - u, kappa, 0) + f_kappa_regularized(v + u, kappa, 0)
mass = np.trapezoid(fini_func_raw(v), v)
fini_func = lambda v: fini_func_raw(v)/mass
fini = fini_func(v)

# Equilibrium
feq = f_kappa_regularized(v, kappa, a)
feq /= np.trapezoid(feq, v)

#fmax = np.exp(-v**2/2)/np.sqrt(2*np.pi)

f = fini.copy()
fnew = fini.copy()

tabmass = []
tabrelax = []
tabl2norm = []
tabmean_u = []

mat_imp, mat_CN_LHS, mat_CN_RHS = fd_time_matrices(v, dt, kappa, a)
LU_imp = lu_factor(mat_imp)

plt.plot(v, feq, 'r', label=r'$f_{eq}$', linewidth=2, linestyle='--')
plt.plot(v, fini, color='yellow', label=r'$f_{in}$', linewidth=2)
for l in range(1, Nt+1):
    fnew[1:Nv] = lu_solve(LU_imp, f[1:Nv])
    fnew[0] = 0
    fnew[Nv] = 0
    f = fnew.copy()

    mass = np.trapezoid(f, v)
    l2norm = np.trapezoid((f - feq)**2, v)
    relax = np.trapezoid((f - feq)**2/feq, v)
    mean_u = np.trapezoid(v*f, v)

    tabmass.append(mass)
    tabl2norm.append(np.sqrt(l2norm))
    tabrelax.append(np.sqrt(relax))
    tabmean_u.append(mean_u)

    if l == 10:
        plt.plot(v, f, 'b', label=f't = {l*dt:.2f}', linewidth=2, linestyle=':')
    if l == 20:
        plt.plot(v, f, color='cyan', label=f't = {l*dt:.2f}', linewidth=2)
    if l == 40:
        plt.plot(v, f, color='green', label=f't = {l*dt:.2f}', linewidth=2)
    #if l == 7:
    #    plt.plot(v, f, color='yellow', label=f't = {l*dt:.2f}', linewidth=2)
    if l == 100:
        plt.plot(v, f, color='purple', label=f't = {l*dt:.2f}', linewidth=2)

plt.xlabel('v')
plt.ylabel('f(t,v)')
plt.legend()
plt.title('Time evolution of the velocity distribution function')
plt.show()

# Mass
plt.figure()
#plt.loglog(tt[1:], tabl2norm, 'b', label=r'$||f - f_\infty||_2$')
#plt.loglog(tt[1:], tabrelax, 'r', label=r'$||f - f_\infty||_{\omega}$')
plt.plot(tt[1:], tabmass, 'r', label='mass')
plt.xlabel('t')
plt.ylabel('mass')
plt.legend()
plt.title('Mass')
plt.show()
