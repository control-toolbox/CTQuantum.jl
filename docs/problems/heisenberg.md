The system is a chain of ``p = 4`` spins 1/2, whose space is ``(\mathbf{C}^2)^{\otimes 4}``, of dimension ``n = 2^4 = 16``. With ``X_a``, ``Y_a`` and ``Z_a`` the spin matrices (the Pauli matrices divided by 2) on the site ``a``, the Hamiltonian is the sum of a Heisenberg coupling between neighbours, which is the drift, and of two controls on each spin:

```math
H(u) = \sum_{a=1}^{p-1} \bigl(X_a X_{a+1} + Y_a Y_{a+1} + Z_a Z_{a+1}\bigr) + \sum_{a=1}^{p} \bigl(u_{2a-1} X_a + u_{2a} Y_a\bigr), \qquad u \in \mathbf{R}^{2p} = \mathbf{R}^8.
```

The state is the propagator ``q(t)``, a unitary matrix of size ``16 \times 16``, and the final time ``t_f = 50`` is fixed. For a target gate ``V`` on the whole chain, the problem is

```math
\begin{aligned}
\min_{u}\quad & 1 - \frac{1}{n^2}\,\bigl|\mathrm{tr}\bigl(V^\dagger q(t_f)\bigr)\bigr|^2 \\
\text{subject to}\quad & \dot q(t) = -i\,H(u(t))\,q(t), \quad t \in [0, t_f], \qquad q(0) = I, \\
& -1 \le u_i(t) \le 1, \quad i = 1, \dots, 2p, \quad t \in [0, t_f].
\end{aligned}
```

The target ``V`` is the final value of the same dynamics for known controls, each a sum of three sines and three cosines, scaled to a maximum of 1/3. These controls satisfy the bounds, so the minimum of the cost is zero. The controls are sought constant on each of ``N = 1000`` equal intervals.
