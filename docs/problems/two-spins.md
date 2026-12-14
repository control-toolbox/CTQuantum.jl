The system is made of two spins 1/2, an electron (site 1) and a nucleus (site 2), so its space is ``\mathbf{C}^2 \otimes \mathbf{C}^2``, of dimension ``n = 4``. On each site, ``X``, ``Y`` and ``Z`` are the spin matrices, that is the Pauli matrices divided by 2, and an index gives the site: ``Z_1 = Z \otimes I`` and ``X_2 = I \otimes X``, for example. In the rotating frame and with ``\hbar = 1``, the Hamiltonian is

```math
H(u) = \omega\, Z_2 + A\, Z_1 Z_2 + B\, Z_1 X_2 + u_1 X_1 + u_2 Y_1, \qquad \omega = 0.2, \quad A = 1, \quad B = 0.5.
```

The first three terms are the drift: the precession of the nucleus, then its parallel and transverse couplings to the electron. The controls ``u = (u_1, u_2)`` are the two quadratures of the field that drives the electron. No control acts on the nucleus.

The state is the propagator ``q(t)``, a unitary matrix of size ``4 \times 4``. The final time ``t_f = 60`` is fixed, and the target is the gate CNOT, whose control is the electron. Since the global phase of a gate has no physical meaning, the cost is the infidelity up to this phase, and the problem is

```math
\begin{aligned}
\min_{u}\quad & 1 - \frac{1}{16}\,\bigl|\mathrm{tr}\bigl(\mathrm{CNOT}^\dagger\, q(t_f)\bigr)\bigr|^2 \\
\text{subject to}\quad & \dot q(t) = -i\,H(u(t))\,q(t), \quad t \in [0, t_f], \qquad q(0) = I, \\
& u_1^2(t) + u_2^2(t) \le 1, \quad t \in [0, t_f].
\end{aligned}
```

The cost belongs to ``[0, 1]``, and it is zero if and only if ``q(t_f)`` is the CNOT up to a phase. The constraint limits the amplitude of the field, whatever its phase. The controls are sought constant on each of ``N = 300`` equal intervals.
