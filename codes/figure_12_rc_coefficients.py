# RC coefficients as functions of time.

import sys
sys.path.append('..')
import numpy as np
import matplotlib.pyplot as plt
from numpy import linalg as LA
from common import f_kappa
from rc_common import calcul_coef, matrix_penta

# Parameters
N = 10
kappa = 3
u = 2

Nt = 2000
tmax = 20
dt = tmax/Nt
T = np.linspace(0, tmax, Nt+1)

F_0 = lambda v: f_kappa(v - u, kappa) + f_kappa(v + u, kappa)
mass_init = 2
F_0_norm = lambda v: F_0(v)/mass_init

f_0 = calcul_coef(N, F_0_norm, kappa)
Npar = N//2
M = matrix_penta(Npar, kappa)

L_CN_rhs = np.eye(Npar+1) + 0.5*dt*M
L_CN_lhs = np.eye(Npar+1) - 0.5*dt*M

f = f_0.copy()
alpha_0, alpha_2, alpha_4, alpha_6, alpha_8 = [], [], [], [], []

for i in range(1, Nt+1):
    f = LA.solve(L_CN_lhs, L_CN_rhs @ f)
    alpha_0.append(f[0])
    alpha_2.append(f[1])
    alpha_4.append(f[2])
    alpha_6.append(f[3])
    alpha_8.append(f[4])

plt.figure()
plt.plot(T[1:], alpha_0, 'r', label=r'$\mathfrak{a}_0$', linestyle='-', linewidth=2)
plt.plot(T[1:], alpha_2, 'b', label=r'$\mathfrak{a}_2$', linestyle='--', linewidth=2)
plt.plot(T[1:], alpha_4, 'g', label=r'$\mathfrak{a}_4$', linestyle=':', linewidth=2)
plt.plot(T[1:], alpha_6, color='purple', label=r'$\mathfrak{a}_6$', linestyle='-.', linewidth=2)
plt.plot(T[1:], alpha_8, color='cyan', label=r'$\mathfrak{a}_8$', linestyle='-', linewidth=2)
plt.axhline(0, color='black', linewidth=1)
plt.xlabel(r'$t$')
plt.ylabel(r'$\mathfrak{a}_k(t)$')
plt.legend()
plt.title('Time evolution of coefficients for RC')
plt.show()

print(alpha_0[-1], alpha_2[-1])
