The system is a chain of ``p = 10`` qubits, whose space is ``(\mathbf{C}^2)^{\otimes 10}``, of dimension ``n = 2^{10} = 1024``. With ``X_a``, ``Y_a`` and ``Z_a`` the spin matrices (the Pauli matrices divided by 2) on the site ``a``, the Hamiltonian is the sum of a coupling between neighbours, which is the drift, and of two controls on each qubit:

```math
H(u) = J \sum_{a=1}^{p-1} Z_a Z_{a+1} + w \sum_{a=1}^{p} \bigl(u_{2a-1} X_a + u_{2a} Y_a\bigr), \qquad J = 0.8\,\pi, \quad w = 2\pi, \qquad u \in \mathbf{R}^{2p} = \mathbf{R}^{20}.
```

The time is in nanoseconds, and the coefficients are angular frequencies. With the Pauli matrices in place of the spin matrices, the coupling is ``J/4 = 2\pi \cdot 0.1``, that is 100 MHz, and the largest drive is ``w/2 = 2\pi \cdot 0.5``, that is 500 MHz.

The state is the propagator ``q(t)``, a unitary matrix of size ``1024 \times 1024``, and the final time ``t_f = 2p = 20`` is fixed. The target is a Hadamard gate on each qubit, and the problem is

```math
\begin{aligned}
\min_{u}\quad & 1 - \frac{1}{n^2}\,\bigl|\mathrm{tr}\bigl(V^\dagger q(t_f)\bigr)\bigr|^2, \qquad V = \Bigl(\frac{1}{\sqrt 2}\begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix}\Bigr)^{\otimes p} \\
\text{subject to}\quad & \dot q(t) = -i\,H(u(t))\,q(t), \quad t \in [0, t_f], \qquad q(0) = I, \\
& -1 \le u_i(t) \le 1, \quad i = 1, \dots, 2p, \quad t \in [0, t_f].
\end{aligned}
```

Without the coupling, each qubit would be a separate problem. The coupling cannot be switched off: the controls must undo its effect on the whole chain while they make the gate. The minimum of the cost is not known. The controls are sought constant on each of ``N = 10p = 100`` equal intervals.
