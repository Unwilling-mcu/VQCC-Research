# V225 chemistry — a deletion bound for the fixed quantized dictionary

The V222 orbital dictionary cannot reach ten address bits by deleting rows and refitting their weights. This is a numerical certificate for this dictionary. It leaves rotations changing the surviving vectors open.

## Model and relaxation

Using the verifier's fixed shift, form the two-body target T in symmetric orbital-pair coordinates. Scale off-diagonals by √2 to preserve the Frobenius norm. Each of the 1,143 quantized two-body orbitals gives a row of D from its vector outer product. Retain the 76 one-body addresses. The native one-shot-per-address diagnostic reproduced all 1,219 rows. The independent reconstruction agreed with the organizer's two-body metric within 1e−9.

Write Dᵀ=QR, B=QᵀTQ and ρ=‖T−QBQᵀ‖_F. Allow any symmetric coefficient matrix over retained rows, even indefinite and mixing groups. Its prediction QAQᵀ incurs squared error ρ²+‖B−A‖²_F. This relaxation drops the normalization, rank and one-body constraints, so a failure here rules out any weight refit under those constraints.

## A simultaneous witness for arbitrary deletion sets

For row i take unit zᵢ proportional to column i of R⁻ᵀ. A retained-only fit after deleting i must satisfy Azᵢ=0. Define τᵢ=‖Bzᵢ‖², uᵢ=Bzᵢ/√τᵢ, wᵢ=(min τ/τᵢ)^(3/4). The Frobenius inner product of E=B−A with

    Hᵢ = √wᵢ (zᵢuᵢᵀ + uᵢzᵢᵀ)/2

is √(wᵢτᵢ) on each deleted row. The Gram matrix G of these symmetric witnesses has entries √(wᵢwⱼ)[(zᵢ·zⱼ)(uᵢ·uⱼ)+(zᵢ·uⱼ)(uᵢ·zⱼ)]/2. Hence the sum of squared inner products for any subset cannot exceed λmax(G)‖E‖²_F. Summing the k smallest wᵢτᵢ gives a lower bound for every deletion of k rows. We selected the power 3/4 after comparing weights on this deterministic matrix. It does not use verifier draws.

The all-row spectral cap was 0.838574853 with a 1e−8 guard and numerical Cholesky check. This floating-point calculation is not an interval proof. QR condition number was approximately 384. Independent exhaustive subset comparisons on small matrices are in tests/test_v225_projection.py.

## Consequences

- Any 195 deletions, as required for 1,024 addresses, give error at least 0.0236622 against the 0.020 cap. Even 126 deletions fail this screen.
- An independent projector recomputed from retained rows confirms the best whole-group deletion at 0.03605058. None of the nine groups can be removed intact.
- With fixed normalization and 405 qubits, a 3% cost reduction needs at most 3,027 loader Toffolis per pass versus 3,220 today. Eight groups of 127 would relax that budget to 3,241 at 404 qubits, but fail the whole-group screen.

An architectural change must introduce new directions or change the loading algorithm. Address permutation alone preserves the span. A promising follow-up is to use dominant residual directions to propose replacement quantized Givens trees jointly with a loader budget. No altered portfolio qualified. The original Python screen imports the unchanged organizer helpers and reads the protected V222 compiled benchmark. See [receipt](../receipts/v225-chemistry.json).
