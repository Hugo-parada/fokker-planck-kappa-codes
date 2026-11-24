# FD Crank-Nicolson reference solutions.

import sys
sys.path.append('..')
import pickle
import numpy as np
from scipy.sparse import diags, eye
from scipy.sparse.linalg import splu
from fd_common import fd_operator_diagonals, two_bump_initial


## Functions ##

# Snapshots at t = 0, 0.2, 2, 5, 10
def generate_reference(kappa, a, filename):
    vmax = 25
    Nv = 10000
    T = 10
    dt = 1e-3
    v = np.linspace(-vmax, vmax, Nv+1)

    lower, diag, upper = fd_operator_diagonals(v, kappa, a)
    A = diags([lower, diag, upper], [-1, 0, 1], format='csc')
    I = eye(Nv-1, format='csc')
    LU = splu((I - 0.5*dt*A).tocsc())
    R = (I + 0.5*dt*A).tocsr()

    f = two_bump_initial(v, kappa, 2)
    snapshots = {0.0: f.copy()}
    Nt = int(round(T/dt))
    for n in range(1, Nt+1):
        f[1:Nv] = LU.solve(R @ f[1:Nv])
        f[0] = 0
        f[Nv] = 0
        t = n*dt
        for t_snap in [0.2, 2.0, 5.0, 10.0]:
            if t_snap not in snapshots and abs(t - t_snap) <= 0.5*dt:
                snapshots[t_snap] = f.copy()

    with open(filename, 'wb') as file:
        pickle.dump({'v': v, 'dt': dt, 'kappa': kappa, 'a': a, 'snapshots': snapshots}, file)
    print(filename, 'saved:', sorted(snapshots))


generate_reference(3, 0, 'reference_kappa3.pkl')
generate_reference(31, 0, 'reference_kappa31.pkl')
generate_reference(31, 0.001, 'reference_kappa31_regularized.pkl')
