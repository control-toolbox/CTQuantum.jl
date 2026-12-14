The system has nine sites: the electron spin of an NV centre, a spin 1 (site 1), and eight nuclear spins 1/2 (sites 2 to 9). Its space is ``\mathbf{C}^3 \otimes (\mathbf{C}^2)^{\otimes 8}``, of dimension ``n = 3 \times 2^8 = 768``. On each site, ``X``, ``Y`` and ``Z`` are the spin matrices of its dimension. Each nucleus is coupled to the electron, and the nuclei are not coupled to one another:

```math
H(u) = H_0 + u_1 X_1 + u_2 Y_1, \qquad
H_0 = \gamma\, Z_1^2 + \sum_{k=2}^{9} \bigl(\omega\, Z_k + \alpha_k\, Z_1 Z_k + \beta_k\, Z_1 X_k\bigr),
```

with ``\gamma = 1``, ``\omega = 0.1``, and couplings that differ from one nucleus to the next, ``\alpha_k = 0.4 + 0.05\,(k - 2)`` and ``\beta_k = 0.2 + 0.03\,(k - 2)``. The two controls act on the electron only: the eight nuclei are reached through it.

The state is the propagator ``q(t)``, a unitary matrix of size ``768 \times 768``, and the final time ``t_f = 50`` is fixed. For a target gate ``V`` on the whole register, the problem is

```math
\begin{aligned}
\min_{u}\quad & 1 - \frac{1}{n^2}\,\bigl|\mathrm{tr}\bigl(V^\dagger q(t_f)\bigr)\bigr|^2 \\
\text{subject to}\quad & \dot q(t) = -i\,H(u(t))\,q(t), \quad t \in [0, t_f], \qquad q(0) = I, \\
& -1 \le u_i(t) \le 1, \quad i = 1, 2, \quad t \in [0, t_f].
\end{aligned}
```

The target ``V`` is the final value of the same dynamics for known controls, each a sum of three sines and three cosines, scaled to a maximum of 1/3. These controls satisfy the bounds, so the minimum of the cost is zero. The controls are sought constant on each of ``N = 1000`` equal intervals.
