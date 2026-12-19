The system is a chain of ``p = 6`` spins 1/2, whose space is ``(\mathbf{C}^2)^{\otimes 6}``, of dimension ``n = 2^6 = 64``. With ``X_a``, ``Y_a`` and ``Z_a`` the spin matrices (the Pauli matrices divided by 2) on the site ``a``, the Hamiltonian is the sum of the Heisenberg coupling ``H_c`` and of two controls on each spin:

```math
H(u) = H_c + \sum_{a=1}^{p} \bigl(u_{2a-1} X_a + u_{2a} Y_a\bigr), \qquad
H_c = \sum_{a=1}^{p-1} \bigl(X_a X_{a+1} + Y_a Y_{a+1} + Z_a Z_{a+1}\bigr), \qquad u \in \mathbf{R}^{2p} = \mathbf{R}^{12}.
```

The state is a vector ``\psi(t) \in \mathbf{C}^{64}`` of norm 1, which starts from ``|010101\rangle``. The final time ``t_f = 4`` is fixed, and the cost is the energy of the coupling in the final state:

```math
\begin{aligned}
\min_{u}\quad & \langle \psi(t_f), H_c\, \psi(t_f)\rangle \\
\text{subject to}\quad & \dot\psi(t) = -i\,H(u(t))\,\psi(t), \quad t \in [0, t_f], \qquad \psi(0) = |010101\rangle, \\
& u_{2a-1}^2(t) + u_{2a}^2(t) \le 1, \quad a = 1, \dots, p, \quad t \in [0, t_f].
\end{aligned}
```

The cost is bounded below by the lowest eigenvalue of ``H_c``, and this bound is reached if and only if ``\psi(t_f)`` is a ground state of the coupling. Without control, the energy ``\langle\psi(t), H_c\,\psi(t)\rangle`` would be constant: only the drives can lower it. The controls are sought constant on each of ``N = 100`` equal intervals.

The second result of the page is the same problem for ``p = 10`` spins, with the start state ``|0101010101\rangle`` and the same final time: the state is in ``\mathbf{C}^{1024}``, there are 20 controls, and the ten disks on 100 intervals make 1000 constraints.
