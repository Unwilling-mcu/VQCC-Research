# V225 inverter decision

Reject this streamed architecture. The cheapest native build reaches 71 qubits, 66,884 mean charged gates before rotation costs, and estimated cost 4,869,648.12. The protected cost is 60,127.79. No full verification or packaging was warranted.

## Shared finite differences

Write x = 2^(21-s) m, where 1 ≤ m < 2 and s is the leading-zero count of the 22-bit input. A reversible normalization checks blocks of 16, 8, 4, 2 and 1 bits and rotates the word left when the block is zero. Each decision survives in a separate qubit. The normalized function is f(m)=1/sqrt(2^p m) with p=1−(s mod 2). The missing multiplier is 2^(floor(s/2)−10).

Let m_i keep i fractional bits of m. The identity

    f(m) = f(m_n) − sum over set bits i>n of [f(m_(i−1)) − f(m_i)]

is exact. A base table uses n high fractional bits and the exponent parity. Each correction table keeps only k=min(i−1,B−i) prefix bits. Replace the omitted bits of m_(i−1) by the midpoint of their discrete range, then evaluate both endpoints of that bit step at this shared prefix. The mean-value theorem bounds the absolute error of each step by max |f''| times the omitted-prefix error times 2^(−i). Since max |f''| ≤ 3/4, a constant k+i roughly balances the steps. This differs from Horner evaluation and avoids replicating a quadratic phase polynomial at every segment.

Table entries are differences of integer square-root values rounded to 30 fractional bits. The native circuit uses Kickmix lookup, temporary ANDs with the current bit, a variable barrel rotation into ten clean positions for exponent scaling, and exact dyadic Z_POW gates. Each stream is undone immediately. After the inverse barrel rotation and temporary AND erasure, HMR on a word w introduces a sign (−1)^(r·w). A second unary address sweep applies exactly that sign by measurement-controlled CZs on the active address flag. Their product is +1. Reverse normalization first rotates right, then clears each decision by repeating the same high-zero check on the restored word.

## Measurements

The [receipt](../receipts/v225-invsqrt.json) compares all 3,133,452 required x against the unchanged official integer target and tolerance in units of 2^−64 turns. The phase model keeps exact integer ticks. The floating-point ratio is only for display. At B=25, 127 inputs fail. At B=26, the worst ratio is 0.654071243 at x=2,162,687 and minimum slack is 258,636,407 ticks. B=27 further increases table storage and was screened numerically only.

Two B=26 circuits were independently simulated on 1,024 shots for each seed 225511 and 225512, including powers of two and neighbors. All phase ticks matched the model, all x were restored and all scratch was zero. The n=12 circuit uses 235 general rotations and one T angle. The n=13 circuit uses 209 general rotations and one T angle with 72 qubits and 66,750 charged gates. Costs use the verifier's synthesis formula with the exhaustive minimum slack and diagnostic operation counts. These panels are diagnostics, not official 200,540,928-shot verification.

The dominant expense is two unary traversals over 32,704 entries. Even a single ordinary dense unary traversal would exceed the 5% target budget of about 2,596 gates at the input width alone. The failure applies to this lookup architecture. A further search would need to compress the nonlinear mantissa map itself, for example by synthesizing several high-order differences jointly as a small Boolean network.

## Reproduction and attribution

The source is an independent implementation. Only the benchmark's pinned Kickmix binary and organizer-provided reference, bit conversion, register and cost helpers are imported. No competitor source or binary is embedded. Set OFFICIAL to the private competition directory and use Python 3.13 with NumPy.

```sh
PYTHONPATH=.:"$OFFICIAL/kickmix":"$OFFICIAL/verifiers" python -m src.invsqrt.v225_stream
```
