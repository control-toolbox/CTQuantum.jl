The system has two sites, a transmon of which four levels are kept (site 1) and a mode of the cavity, kept to its first twelve levels (site 2). Its space is ``\mathbf{C}^4 \otimes \mathbf{C}^{12}``, of dimension ``n = 48``. Let ``a_1`` be the lowering operator of the transmon, defined by ``a\,|j\rangle = \sqrt{j}\,|j-1\rangle``, and let ``n_1 = a_1^\dagger a_1`` and ``n_2 = a_2^\dagger a_2`` be the numbers of excitations of the transmon and of the cavity. The Hamiltonian is

```math
\begin{aligned}
H(u) &= H_0 + u_1\, \frac{a_1 + a_1^\dagger}{2} + u_2\, \frac{i\,(a_1^\dagger - a_1)}{2}, \\
H_0 &= \Delta\, n_1 + \eta\, (a_1^\dagger)^2 a_1^2 + \chi\, n_1 n_2,
\end{aligned}
```

where ``\Delta = 0.1`` is the detuning of the transmon, ``\eta = -3`` its anharmonicity, and ``\chi = -0.5`` the dispersive coupling: the frequency of the transmon is shifted by ``\chi`` for each photon in the cavity. The two controls are the quadratures of the drive of the transmon, and the cavity is not driven.

The state is the propagator ``q(t)``, a unitary matrix of size ``48 \times 48``, and the final time ``t_f = 50`` is fixed. For a target gate ``V``, the problem is

```math
\begin{aligned}
\min_{u}\quad & 1 - \frac{1}{n^2}\,\bigl|\mathrm{tr}\bigl(V^\dagger q(t_f)\bigr)\bigr|^2 \\
\text{subject to}\quad & \dot q(t) = -i\,H(u(t))\,q(t), \quad t \in [0, t_f], \qquad q(0) = I, \\
& u_1^2(t) + u_2^2(t) \le 1, \quad t \in [0, t_f].
\end{aligned}
```

The target ``V`` is the final value of the same dynamics for known controls, each a sum of three sines and three cosines, scaled to a maximum of 1/3. These controls satisfy the constraint, so the minimum of the cost is zero. The controls are sought constant on each of ``N = 1000`` equal intervals.
