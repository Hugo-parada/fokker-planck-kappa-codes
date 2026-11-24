# Kappa distributions and Maxwellian.

import sys
sys.path.append('..')
import numpy as np
import matplotlib.pyplot as plt
from common import f_kappa

v = np.linspace(-10, 10, 2001)
for kappa in [2, 3, 4, 10, 20]:
    plt.plot(v, f_kappa(v, kappa), label=rf'$\kappa={kappa}$')

maxwell = np.exp(-v**2/2)/np.sqrt(2*np.pi)
plt.plot(v, maxwell, '--', label='Maxwellian')
plt.xlabel('v')
plt.ylabel(r'$f_\kappa(v)$')
plt.title(r'First-kind $\kappa$ distributions')
plt.legend()
plt.tight_layout()
plt.show()
