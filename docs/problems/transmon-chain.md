The system is a chain of ``p = 5`` transmons, each an anharmonic oscillator of which the four lowest levels are kept. Its space is ``(\mathbf{C}^4)^{\otimes 5}``, of dimension ``n = 4^5 = 1024``. Let ``a_k`` be the lowering operator of the transmon ``k``, defined by ``a\,|j\rangle = \sqrt{j}\,|j-1\rangle``. The Hamiltonian is ``H(u) = H_0 + H_c(u)``, where the drift has a detuning, an anharmonicity and an exchange of excitations between neighbours, and where each transmon has its own drive, with two quadratures:

```math
\begin{aligned}
H_0 &= \sum_{k=1}^{p} \Bigl(\Delta\, a_k^\dagger a_k + \eta\, (a_k^\dagger)^2 a_k^2\Bigr) + J \sum_{k=1}^{p-1} \bigl(a_k^\dagger a_{k+1} + a_k a_{k+1}^\dagger\bigr), \qquad \Delta = 0.1, \quad \eta = -3, \quad J = 0.2, \\
H_c(u) &= \sum_{k=1}^{p} \Bigl(u_{2k-1}\, \frac{a_k + a_k^\dagger}{2} + u_{2k}\, \frac{i\,(a_k^\dagger - a_k)}{2}\Bigr), \qquad u \in \mathbf{R}^{2p} = \mathbf{R}^{10}.
\end{aligned}
```

The state is the propagator ``q(t)``, a unitary matrix of size ``1024 \times 1024``, and the final time ``t_f = 50`` is fixed. For a target gate ``V`` on the whole chain, all levels included, the problem is

```math
\begin{aligned}
\min_{u}\quad & 1 - \frac{1}{n^2}\,\bigl|\mathrm{tr}\bigl(V^\dagger q(t_f)\bigr)\bigr|^2 \\
\text{subject to}\quad & \dot q(t) = -i\,H(u(t))\,q(t), \quad t \in [0, t_f], \qquad q(0) = I, \\
& -1 \le u_i(t) \le 1, \quad i = 1, \dots, 2p, \quad t \in [0, t_f].
\end{aligned}
```

The target ``V`` is the final value of the same dynamics for known controls, each a sum of three sines and three cosines, scaled to a maximum of 1/3. These controls satisfy the bounds, so the minimum of the cost is zero. The controls are sought constant on each of ``N = 1000`` equal intervals.
