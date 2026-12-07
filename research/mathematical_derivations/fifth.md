# Sparse fifth-power interpolation

Take the V213 field basis and write x as A(theta), where A(t) has degree at most two over GF(16). In characteristic two, A(t)^4 has support in {0,4,8}. Multiplication by A(t) confines A(t)^5 to degrees {0,1,2,4,5,6,8,9,10}. The eleven consecutive degrees used by the dense interpolant therefore contain two redundant coordinates.

Evaluation on all sixteen base-field elements is injective on this subspace because a nonzero polynomial of degree at most ten has at most ten roots. Row reduction can select nine independent evaluations. The inverse evaluation matrix recovers exactly the nine coefficients. Evaluation at theta and embedding in GF(4096) are binary-linear. Each local fifth power uses three quadratic products, yielding 27 CCX before any accidental cancellations. This is a construction, without a lower-bound claim.

Each nonlinear term exposes two independent source parity pivots by reversible linear transformations and conjugates a target update by target-only fanout. Undoing those transformations restores the source and adds the term to arbitrary target data. Composing the terms preserves that contract. The field and wire-order regression compares all 4,096 sources against independent polynomial multiplication modulo 0x1053.
