The system is a chain of three spins 1/2, whose space is ``(\mathbf{C}^2)^{\otimes 3}``, of dimension ``n = 8``. With ``X_a``, ``Y_a`` and ``Z_a`` the spin matrices (the Pauli matrices divided by 2) on the site ``a``, the Hamiltonian is the sum of a Heisenberg coupling between neighbours and of two controls on each spin:

```math
H(u) = \sum_{a=1}^{2} \bigl(X_a X_{a+1} + Y_a Y_{a+1} + Z_a Z_{a+1}\bigr) + \sum_{a=1}^{3} \bigl(u_{2a-1} X_a + u_{2a} Y_a\bigr), \qquad u \in \mathbf{R}^6.
```

The state is a vector ``\psi(t) \in \mathbf{C}^8`` of norm 1. It starts from ``|100\rangle``, where the excitation is on the first spin, and it must reach ``|001\rangle``, where the excitation is on the last one, up to a phase and to an infidelity of ``10^{-3}``. The final time ``t_f`` is free, and it is the cost:

```math
\begin{aligned}
\min_{u,\,t_f}\quad & t_f \\
\text{subject to}\quad & \dot\psi(t) = -i\,H(u(t))\,\psi(t), \quad t \in [0, t_f], \qquad \psi(0) = |100\rangle, \\
& 1 - \bigl|\langle 001 | \psi(t_f)\rangle\bigr|^2 \le 10^{-3}, \\
& u_{2a-1}(t)^2 + u_{2a}(t)^2 \le 1, \quad a = 1, 2, 3, \quad t \in [0, t_f], \\
& 1 \le t_f \le 20.
\end{aligned}
```

The controls that start this solve come from a first problem, with the same dynamics and the same disks, but where the time is fixed and the infidelity is the cost:

```math
\min_{u}\ 1 - \bigl|\langle 001 | \psi(12)\rangle\bigr|^2.
```

In both problems, the controls are sought constant on each of ``N = 100`` equal intervals, whose length follows ``t_f`` in the second one.
