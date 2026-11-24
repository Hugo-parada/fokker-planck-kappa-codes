# Coulombian and turbulent friction.

import sys
sys.path.append('..')
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erf

# m = v_th = 1, kappa = 1/(2 d_*)
kappa = 3
dstar = 1/(2*kappa)
a = 0.012
v = np.linspace(1e-5, 15, 3000)

phi = erf(v)
phi_prime = 2/np.sqrt(np.pi)*np.exp(-v**2)
G = (phi - v*phi_prime)/(2*v**2)

# -m v gamma(v), gamma(v) = G(v)/v
F_coulomb = G
F_turbulent = G*(1 + a*(1 + dstar*v**2))

plt.plot(v, F_coulomb, ':', label='Coulombian friction, a=0')
plt.plot(v, F_turbulent, label='Turbulent friction, a=0.012')
plt.xlabel('v')
plt.ylabel(r'$-m v\gamma(v)$')
plt.title('Friction force')
plt.legend()
plt.tight_layout()
plt.show()
