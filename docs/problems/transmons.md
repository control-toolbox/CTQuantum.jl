Each transmon is an anharmonic oscillator, of which the levels ``|0\rangle``, ``|1\rangle`` and ``|2\rangle`` are kept, so the space is ``\mathbf{C}^3 \otimes \mathbf{C}^3``, of dimension ``n = 9``. Let ``a_k`` be the lowering operator of the transmon ``k``, defined by ``a\,|j\rangle = \sqrt{j}\,|j-1\rangle``. The Hamiltonian is ``H(u) = H_0 + H_c(u)``, where the drift has a detuning, an anharmonicity and an exchange of excitations, and where each transmon has its own drive, with two quadratures:

```math
\begin{aligned}
H_0 &= \sum_{k=1}^{2} \Bigl(\Delta\, a_k^\dagger a_k + \eta\, (a_k^\dagger)^2 a_k^2\Bigr) + J\,\bigl(a_1^\dagger a_2 + a_1 a_2^\dagger\bigr), \qquad \Delta = 0.1, \quad \eta = -3, \quad J = 0.2, \\
H_c(u) &= \sum_{k=1}^{2} \Bigl(u_{2k-1}\, \frac{a_k + a_k^\dagger}{2} + u_{2k}\, \frac{i\,(a_k^\dagger - a_k)}{2}\Bigr), \qquad u \in \mathbf{R}^4.
\end{aligned}
```

The state is a vector ``\psi(t) \in \mathbf{C}^9`` of norm 1. It goes from the ground state ``|00\rangle`` to the Bell state ``\varphi = (|00\rangle + |11\rangle)/\sqrt{2}`` in the fixed time ``t_f = 20``. Let ``P`` be the orthogonal projector on the space spanned by the vectors ``|ij\rangle`` such that ``i = 2`` or ``j = 2``: then ``\langle\psi(t), P\,\psi(t)\rangle`` is the population outside the two qubits, the leakage. The problem is

```math
\begin{aligned}
\min_{u}\quad & 1 - \bigl|\langle \varphi, \psi(t_f)\rangle\bigr|^2 \\
\text{subject to}\quad & \dot\psi(t) = -i\,H(u(t))\,\psi(t), \quad t \in [0, t_f], \qquad \psi(0) = |00\rangle, \\
& \langle\psi(t_f/2), P\,\psi(t_f/2)\rangle \le 10^{-3}, \\
& -1 \le u_i(t) \le 1, \quad i = 1, \dots, 4, \quad t \in [0, t_f].
\end{aligned}
```

The leakage is limited at half time only. The controls are sought constant on each of ``N = 200`` equal intervals.
