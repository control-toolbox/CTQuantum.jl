# [The method](@id quoc-method)

This page is a summary. The method is described in detail in the preprint [*quOC: optimal control of quantum gates*](https://doi.org/10.5281/zenodo.25815400) (J.-B. Caillau, D. Tinoco, 2026).

## Direct shooting

The unknowns of the optimisation are the controls ``u_0, \dots, u_{N-1}`` and the variable ``v`` only. The state is a function of them, computed by integration from ``q(t_0) = E``. The optimisation problem then has no equation for the dynamics, and its size does not depend on the dimension of the quantum system.

## Splitting in layers

On an interval the controls are constant, and the step of length ``h`` is ``e^{-ihH(u_j, v)}``. The full matrix ``H`` is never formed. Its terms are grouped into *blocks*, on one or two sites, and the blocks into *layers* of blocks that commute. The exponential of a layer is the product of the exponentials of its blocks, which are small matrices. For instance, the even and the odd bonds of a chain are two layers; and the couplings of a central spin with all its neighbours are a single one when they are diagonal on that spin, although they share a site.

The layers are combined by a composition of [Blanes and Moan](https://doi.org/10.1016/S0377-0427(01)00492-7), of order 4. Each step is a product of unitary matrices, so the state stays unitary up to rounding. Several ways to form the layers are compared before the solve, by the number of operations and by the error measured.

For a system of dimension at most 64, the exponential of the whole matrix competes with the layers, and has no splitting error.

## Gradient

The gradient is that of the discretised problem, exact up to rounding. It is computed by an adjoint written by hand: a backward pass that carries the adjoint of the state. Since the steps are unitary, this pass computes the states again from the final one, by the inverse gates, instead of storing them. The cost of a gradient is a few propagations, whatever the number of controls, and no state is kept along the way: only the tables of the gates grow with the number of intervals.

## Optimisation

MadNLP or Ipopt solve the problem by an interior point method, with a limited-memory approximation of the Hessian. Bounds and constraints are handled by the solver, not by penalties.

## Verification

The splitting error is not seen by the optimisation. Each result is therefore propagated again with twice as many steps, and the two final states are extrapolated at the order of the composition, which gives a much more accurate state, hence the cost and the constraints to compare with those of the model. This takes about three propagations. It is an estimate of the error, not a bound: it assumes steps small enough for the error to decrease at the expected order. The option `exact_check` also compares the result, once, with the exponentials of the whole matrix.

When the gap is larger than `refine_tol`, the number of steps per interval is doubled, and the solver starts again from the solution and its multipliers.
