# Evidence for CD-GAUGE

## Scope of the theorems

A fixed label, a shared unit horizon and all initial phases on the original torus are essential to the n1024 statement. Each label may have its own smooth, time-dependent field. The continuous circuit is allowed arbitrary couplings. A positive certificate establishes existence. It does not recover the original trained field or supply a circuit design. The code interprets binary32 weights as exact real coefficients. An observed CPU result also depends on the implementation of the clock, trigonometric functions and decoder.

| Question | Test and observable | Record |
| --- | --- | --- |
| Does the released step merge states? | Single quarter-turn configuration 02111020 at h = 1/10. The factor splits into blocks of sizes five and three. Their signs in ascending width order are −+, +−, −+. | charts.py and results/charts.log |
| Can a continuous device uniformly match conditioning phases? | The binary patterns 01000000, 00000011 and 01110011 give lower bounds 0.024, 0.010 and 0.021 radians in wrapped vector distance. These apply also on the seven-dimensional quotient. | charts.py and patterns.py |
| How many inputs share the endpoint? | For k marked steps the constructive lower bound is k + 1. Regularity of the terminal factor value gives 2k + 1. On n1024 the final sign detects 1,464 rows, first meetings detect 2,998, and inverse charts extend coverage to 3,000. | results/signs.csv, paths.py, results/tables/multiplicity.csv |
| Does changing the solver change decoded measurements? | At fixed labels, starts, weights and decoding, adaptive minus native gives 4.48722 Clean-FID and −0.08338 Recall@5 on the pooled 3,000 rows. These are separate from the proof. | paired.py, report.py and data/quality.json |

## Why 219 is an if-and-only-if statement

The earlier certificate covers 100–214 for every label, extends to 218 for label 7, and proves uniform positivity for all labels from 219 onward. This alone settles the last excluded count. The new finite proof also excludes every smaller integer. No monotonicity of a sampled determinant or an injectivity test is assumed.

1. For N from 1 to 19, threshold.py tests the exact 8 by 8 step matrix scaled by N times 2^96. It searches binary phases and adds a quarter turn for N = 17. The output stores the signed numerator and the code in units of π/2.
2. For N from 20 to 99, row 652 is aligned using main and drive signs. The program holds the drive and row 652 fixed, repeatedly flips the largest other diagonal pull and verifies the result by direct integer multiplication. At most 197 flips suffice. The target exceeds 120.36 and all other pulls are below 9.98. Since the symmetric coupling exceeds −9 times the identity, the deleted block has inverse norm below 1/(N−19). The correction is below 66/(N−19). The Schur sign is negative even without a sign assumption on the eight-phase block.
3. For N from 100 to the class-specific endpoint, boundary.py aligns a maximal row with no correction flips. At 218 for class 7 a first resolvent correction keeps the Schur upper bound below −0.0378.
4. For every N at least 219, the joint two-row bound is below 357. Either no row exceeds 209 or every row other than the exceptional one falls below 148. The remaining symmetric block exceeds 62 times the identity. The scalar margin is greater than 219 − 218.279 − 35/62. Invertibility persists throughout interpolation from the identity. The construction in the paper supplies the smooth clock.

Only the simultaneous question has been settled across all step counts. The gray cells in the class plot represent individual cases still open. The figure zooms in on the last counts and contrasts the theorem with a floating-point scan. The negative branch is a certificate of collision. Failure to locate an additional witness proves nothing.

## Right-inverse error and prior work

The error is the infimum over continuous controllers of the largest distance between a request and the output produced by its chosen input. The zero condition is approximate right invertibility in the topology literature. [Geoghegan, p. 293](https://topology.nipissingu.ca/tp/reprints/v04/tp04128s.pdf) records Kozlowski's definition. [Čerin, 1982](https://www.numdam.org/item/CM_1982__45_1_115_0/) gives further context. The metric value retains units and is 1-Lipschitz under uniform perturbations. No claim of priority for the underlying concept or its zero set is made.

The long paper derives composition and product rules, distinguishes limiting and attained sections, and transfers a local degree discrepancy to an observation with approximate input control. A bound using paths between inverse images needs no derivative. For degree-one circle maps the error equals half the largest backward excursion of a lift, capped at half a turn. The lower bound allows every continuous controller. A monotone fit supplies the matching upper bound and smooth approximation. [Stout, 2018](https://web.eecs.umich.edu/~qstout/pap/LinfinityIsoReg.pdf) studies the related uniform isotonic regression problem. The file right_inverse.py gives rational checks for piecewise linear lifts and a numerical evaluation of the closed formula for the Euler example. Its decimal values are illustrations.

Related comparisons include [solver transfer](https://arxiv.org/abs/2007.15386), [inverse modified equations](https://arxiv.org/abs/2206.07335), [mixed-integer invertibility tests](https://proceedings.mlr.press/v211/cui23b.html), [autoencoder topology](https://arxiv.org/abs/2102.08380), [analog generative modeling](https://arxiv.org/abs/2606.27294) and [passive physical devices](https://arxiv.org/abs/2611.36432). The official model claims and their experimental context are mapped in [SOURCES.md](SOURCES.md).
