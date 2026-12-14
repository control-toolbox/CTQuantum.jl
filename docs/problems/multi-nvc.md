The system has four sites: the electron spin 1 and the nuclear spin 1/2 of a first centre (sites 1 and 2), then those of a second one (sites 3 and 4). Its space is ``\mathbf{C}^3 \otimes \mathbf{C}^2 \otimes \mathbf{C}^3 \otimes \mathbf{C}^2``, of dimension ``n = 36``. On each site, ``X``, ``Y`` and ``Z`` are the spin matrices of its dimension. The drift is the sum of the energies of the electrons, of the energies of the nuclei, of the coupling inside each centre, and of the coupling between the two electrons:

```math
\begin{aligned}
H_0 ={}& \sum_{e \in \{1, 3\}} \bigl(D\, Z_e^2 + \omega_S\, Z_e\bigr) + \sum_{k \in \{2, 4\}} \bigl(Q\, Z_k^2 + \omega_I\, Z_k\bigr) \\
&+ \sum_{e \in \{1, 3\}} \bigl(A_\parallel\, Z_e Z_{e+1} + A_\perp\, (X_e X_{e+1} + Y_e Y_{e+1})\bigr) + A_1\, Z_1 Z_3,
\end{aligned}
```

with ``D = 1``, ``\omega_S = 0.5``, ``Q = 0.1``, ``\omega_I = 0.05`` and ``A_\parallel = A_\perp = A_1 = 1``. The field is global: the same two controls act on both electrons,

```math
H(u) = H_0 + u_1\,(X_1 + X_3) + u_2\,(Y_1 + Y_3), \qquad u \in \mathbf{R}^2.
```

The state is the propagator ``q(t)``, a unitary matrix of size ``36 \times 36``, and the final time ``t_f = 5`` is fixed. For a target gate ``V``, and with the maximal amplitude ``\Omega = 0.5``, the problem is

```math
\begin{aligned}
\min_{u}\quad & 1 - \frac{1}{n^2}\,\bigl|\mathrm{tr}\bigl(V^\dagger q(t_f)\bigr)\bigr|^2 \\
\text{subject to}\quad & \dot q(t) = -i\,H(u(t))\,q(t), \quad t \in [0, t_f], \qquad q(0) = I, \\
& u_1^2(t) + u_2^2(t) \le \Omega^2, \quad t \in [0, t_f].
\end{aligned}
```

The target ``V`` is the final value of the same dynamics for a known control ``\bar u = \Omega\,(\cos\phi, \sin\phi)``, whose phase ``\phi`` is a sum of three sines and three cosines of the time. This control has the maximal amplitude at every time: it satisfies the constraint, so the minimum of the cost is zero, and the constraint is active along it. The controls are sought constant on each of ``N = 100`` equal intervals.
