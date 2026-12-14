The system has three sites: the electron spin of the centre, a spin 1 (site 1), and two nuclear spins 1/2 (sites 2 and 3). Its space is ``\mathbf{C}^3 \otimes \mathbf{C}^2 \otimes \mathbf{C}^2``, of dimension ``n = 12``. On each site, ``X``, ``Y`` and ``Z`` are the spin matrices of its dimension; on the electron, ``Z_1`` has the eigenvalues ``1``, ``0`` and ``-1``. The Hamiltonian is

```math
H(u) = H_0 + u_1 X_1 + u_2 Y_1, \qquad
H_0 = \gamma\, Z_1^2 + \sum_{k=2}^{3} \bigl(\omega\, Z_k + \alpha_k\, Z_1 Z_k + \beta_k\, Z_1 X_k\bigr),
```

with ``\gamma = 1`` (the zero-field splitting), ``\omega = 0.1`` (the precession of the nuclei), and the parallel and transverse couplings ``(\alpha_2, \alpha_3) = (0.4, 0.3)`` and ``(\beta_2, \beta_3) = (0.2, 0.15)``. The two controls act on the electron only.

The state is the propagator ``q(t)``, a unitary matrix of size ``12 \times 12``, and the final time ``t_f = 10`` is fixed. For a target gate ``V``, the problem is

```math
\begin{aligned}
\min_{u}\quad & 1 - \frac{1}{n^2}\,\bigl|\mathrm{tr}\bigl(V^\dagger q(t_f)\bigr)\bigr|^2 \\
\text{subject to}\quad & \dot q(t) = -i\,H(u(t))\,q(t), \quad t \in [0, t_f], \qquad q(0) = I, \\
& -1 \le u_i(t) \le 1, \quad i = 1, 2, \quad t \in [0, t_f].
\end{aligned}
```

The target is ``V = \bar q(t_f)``, where ``\bar q`` is the solution of the same dynamics for known controls ``\bar u``, each a sum of three sines and three cosines, scaled to a maximum of 1/3. These controls satisfy the bounds, so the minimum of the cost is zero. The solver does not know them. The controls are sought constant on each of ``N = 100`` equal intervals.
