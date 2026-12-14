The system is that of the [previous NV centre](nv-centre.md): an electron spin 1 (site 1) and two nuclear spins 1/2 (sites 2 and 3), on ``\mathbf{C}^3 \otimes \mathbf{C}^2 \otimes \mathbf{C}^2``, of dimension ``n = 12``. With the spin matrices ``X``, ``Y`` and ``Z`` of each site, the Hamiltonian now depends on an unknown detuning ``\delta`` of the electron, constant in time:

```math
H(u, \delta) = H_0 + \delta\, Z_1 + u_1 X_1 + u_2 Y_1, \qquad
H_0 = \gamma\, Z_1^2 + \sum_{k=2}^{3} \bigl(\omega\, Z_k + \alpha_k\, Z_1 Z_k + \beta_k\, Z_1 X_k\bigr),
```

with ``\gamma = 1``, ``\omega = 0.1``, ``(\alpha_2, \alpha_3) = (0.4, 0.3)`` and ``(\beta_2, \beta_3) = (0.2, 0.15)``.

The second unknown is a phase ``\varphi``, which appears in the target only: the gate ``V`` is wanted up to a rotation of the electron about its axis ``Z``, so the target is ``V_\varphi = e^{-i\varphi Z_1}\, V``. Since ``Z_1`` is diagonal, this multiplies each row of ``V`` by ``e^{-i\varphi m}``, where ``m \in \{1, 0, -1\}`` is the quantum number of the electron in the corresponding basis state. The state is the propagator ``q(t)``, the final time ``t_f = 10`` is fixed, and the problem is

```math
\begin{aligned}
\min_{u,\,\delta,\,\varphi}\quad & 1 - \frac{1}{n^2}\,\bigl|\mathrm{tr}\bigl(V_\varphi^\dagger\, q(t_f)\bigr)\bigr|^2 \\
\text{subject to}\quad & \dot q(t) = -i\,H(u(t), \delta)\,q(t), \quad t \in [0, t_f], \qquad q(0) = I, \\
& -1 \le u_i(t) \le 1, \quad i = 1, 2, \quad t \in [0, t_f], \\
& -0.5 \le \delta \le 0.5, \qquad -\pi \le \varphi \le \pi.
\end{aligned}
```

The gate ``V`` is the final value of the same dynamics for ``\delta = 0.2`` and for known controls, each a sum of three sines and three cosines, scaled to a maximum of 1/3. The minimum of the cost is then zero, reached for these controls with ``\delta = 0.2`` and ``\varphi = 0``, but not only there. The controls are sought constant on each of ``N = 100`` equal intervals.
