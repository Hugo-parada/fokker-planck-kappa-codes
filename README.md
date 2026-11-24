# Spectral schemes for the Fokker–Planck equation with kappa distributions

Python codes for the paper *Spectral scheme for an energetic Fokker-Planck equation with $\kappa$-distribution steady states*.

We solve

$$\partial_t f=\partial_v\big(\eta(v)vf+\partial_v f\big),\qquad \eta(v)=a+\frac{1}{1+v^2/(2\kappa)},$$

whose equilibrium is $f_{\kappa,a}(v)=f_\kappa(v)e^{-av^2/2}$, with $f_\kappa(v)=C_\kappa(1+v^2/(2\kappa))^{-\kappa}$. Three schemes are used:

- FD: finite volumes on $[-v_{max},v_{max}]$ with zero boundary values, implicit Euler or Crank–Nicolson.
- RC: even rational Chebyshev functions on $\mathbb{R}$, with $a=0$.
- GS: orthogonal polynomials for the weight $f_{\kappa,a}$, with $a=0.001$.

## Requirements

```
pip install numpy scipy matplotlib mpmath
```

## Functions

| File | Content |
| --- | --- |
| `common.py` | $f_\kappa$, $f_{\kappa,a}$ and the manufactured solution |
| `fd_common.py` | FD matrices and two-bump initial data |
| `rc_common.py` | RC basis, projection, reconstruction, pentadiagonal matrix, mass |
| `gs_common.py` | moments, modified Chebyshev algorithm, orthogonal polynomials, projection, stiffness matrix |

## Scripts

| File | Paper |
| --- | --- |
| `figure_01_kappa_distributions.py` | Figure 1 |
| `figure_02_friction.py` | Figure 2 |
| `figure_03_fd_evolution.py` | Figure 3 |
| `figure_04_fd_decay.py` | Figure 4 |
| `figures_05_06_profiles.py` | Figures 5 and 6 |
| `figure_07_rc_reconstruction.py` | Figure 7 |
| `figure_08_gs_reconstruction.py` | Figure 8 |
| `figure_09_rc_convergence.py`, `figure_09_gs_convergence.py` | Figure 9 |
| `figure_10_rc_manufactured.py`, `figure_10_gs_manufactured.py` | Figure 10 |
| `figure_11_rc_decay.py`, `figure_11_gs_decay.py` | Figure 11 |
| `figure_12_rc_coefficients.py`, `figure_12_gs_coefficients.py` | Figure 12 |
| `figure_13_rc_coefficients.py`, `figure_13_gs_coefficients.py` | Figure 13 |
| `table_02_fd.py`, `table_02_rc.py`, `table_02_gs.py` | Table 2 |

Figures 5, 6 and 9 use FD reference solutions. Run first

```
python generate_fd_reference.py
```

It writes `reference_kappa3.pkl`, `reference_kappa31.pkl` and `reference_kappa31_regularized.pkl`.

The parameters ($\kappa$, $a$, $N$, grid, time step) are set at the beginning of each script.
