# RC coefficients as functions of the mode index.

import sys
sys.path.append('..')
import numpy as np
import matplotlib.pyplot as plt
from numpy import linalg as LA
from common import f_kappa
from rc_common import calcul_coef, matrix_penta

# Parameters
N = 20
kappa = 3
u = 2

Nt = 100
tmax = 10
dt = tmax/Nt

F_0 = lambda v: f_kappa(v - u, kappa) + f_kappa(v + u, kappa)
mass_init = 2
F_0_norm = lambda v: F_0(v)/mass_init
f_0 = calcul_coef(N, F_0_norm, kappa)

Npar = N//2
M = matrix_penta(Npar, kappa)
L_CN_rhs = np.eye(Npar+1) + 0.5*dt*M
L_CN_lhs = np.eye(Npar+1) - 0.5*dt*M

f = f_0.copy()
for i in range(1, Nt+1):
    f = LA.solve(L_CN_lhs, L_CN_rhs @ f)
    if i == 2*(Nt/100):
        coeff_02 = f.copy()
    if i == 20*(Nt/100):
        coeff_2 = f.copy()
coeff_10 = f.copy()

plt.figure()
indices = 2*np.arange(0, Npar+1)
plt.plot(indices, abs(coeff_02), 'o-', color='red', label=r'$t=0.2$', linewidth=2)
plt.plot(indices, abs(coeff_2), 'o--', color='blue', label=r'$t=2$', linewidth=2)
plt.plot(indices, abs(coeff_10), 'o:', color='green', label=r'$t=10$', linewidth=2)
plt.xlabel(r'$k$')
plt.ylabel(r'$|\mathfrak{a}_k|$')
plt.xticks(indices)
plt.title('Index dependence of coefficients for RC')
plt.legend()
plt.show()
