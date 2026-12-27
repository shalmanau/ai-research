# Finite-cell consistency test

All 37 preregistered paired checks passed. The two programs agreed to maximum absolute error 6.11e−16. Maximum constraint violations were 2.11e−14 for the multiplicity problem and 1.15e−10 for the coefficient problem. No solution assigned positive mass outside the two adjacent multiplicities. This is a property of the returned optima and does not imply uniqueness.

| Phase bins | Largest deviation from continuum formula |
|---:|---:|
| 128 | 7.151e−6 |
| 512 | 4.769e−7 |
| 1,024 | 8.155e−8 |

The cell LP allows a free periodic centering constant. For budgets beyond 1/32 it can leave budget unused. The registered equality construction can instead use the full budget by varying the centering. The LP is a check on the cell objective, the movement normalization and the two breakpoints. It does not independently verify the passage from preimage multiplicities to the continuum cell problem.

Run `.venv/bin/python review/transport/verify_cells.py` from the repository root with one CPU and OpenBLAS/OMP threads fixed to one. The two formulations use the same SciPy HiGHS dual simplex implementation. The symbolic formula is used only after solving. Runtimes vary by host. Raw values are in cell_results.csv.

## Squared error

The independent phase programs for RMS in qp-protocol.md gave solver status Solved for all 30 pairs. The largest primal constraint residual was 8.07e−12 and the coefficient residual was 1.22e−11. Across the two independently written objectives the maximum gap was 2.18e−11. Total returned mass outside adjacent knots stayed below 5.03e−11 in absolute value. No analytical formula was used inside either optimization.

| Phase bins | Largest objective discrepancy | Largest squared movement discrepancy |
|---:|---:|---:|
| 128 | 5.169e−6 | 8.477e−7 |
| 512 | 3.182e−7 | 5.299e−8 |
| 1,024 | 7.956e−8 | 1.325e−8 |

These are checks of the local objective, including the contact threshold, with a different discretized optimization from the absolute-length LP. The continuum approximation still requires the separate proof. Reproduce with NumPy, SciPy and Clarabel 0.11.1 via the shared Python environment and review/transport/verify_qp.py. The results are in qp_results.csv and logs/transport_qp.log.

## Finite convex calibration and geometric identities

All 31,600 local checks of the smooth convex certificate passed, including 10,000 random secant or small-volume cases per KL direction, 5,748 additional tilted cases per direction and 52 integer cases per direction. The maximum positive normalized violation was 5.56e−17. No coefficient was skipped. The limited range $z\ge0.1$ matters for the reverse small-volume penalty. The displayed exponential cannot be used blindly near zero.

All 60,000 first-coordinate count tests matched direct inverse enumeration. In 10,000 products of four elementary shears, the largest entrywise deviation from the intended signed-area-preserving diagonal matrix was 1.78e−14. These checks do not test compilation of arbitrary curved boundaries into finite neural gates.

For $u(y)=1+\mathrm{dist}(y,\mathbb Z)$ with a Gaussian source, the unperturbed interpolation gives scaled forward/reverse KL at $B=1024$ of .0833333315 and .0833333351. Both differ from $1/12$ by at most 1.82e−9. At $B=512$ the deviations were at most 7.26e−9. The integral used eight-point Gauss–Legendre quadrature between adjacent phase knots. Since $R(8)=10$ and $R(-8)=-10$, the omitted teacher probability is below $2\phi(10)/10<1.6\times10^{-23}$. For $B\ge8$, the interpolated KL ratios are in $[7/8,9/8]$, where the second derivatives of either normalized loss are below 2. Thus the omission in the numerator after multiplying by $B^2$ is bounded by the omitted probability. The omission in $C_2$ is bounded by the same probability. This addresses truncation only. The quadrature itself is a numerical consistency check, with no rigorous roundoff certificate.

Reproduce with Python 3.12.14 and NumPy 2.3.5 using review/transport/verify_convex.py. Raw outputs are in convex_results.json and logs/transport_convex.log.

## Scalar banks

The analytic teacher $R(y)=y+0.5\tanh y$ was tested at six rates, with the actual branch weights at every quadrature point. The largest deviation from an asymptotic mean at the two finest levels was .182, below the .30 diagnostic threshold. At $B=128$ the primary equispaced TV estimate is .000926 versus .012328 for 32 independent reusable banks (sample SD .005811), a ratio of 13.31. On the finer independent quadrature the equispaced value is .000932. Forward KL is $2.69\cdot10^{-6}$ compared to $5.16\cdot10^{-4}$ with random-bank SD $5.20\cdot10^{-4}$. Mean squared movement is $3.1044\cdot10^{-10}$ vs $3.1046\cdot10^{-10}$. Variability over banks is substantial. The largest mass error of the stratified quadrature across all conditions was .001315. These are numerical estimates, not certified integral intervals. All rate, bank and quadrature records are retained.

In the second scalar model, the number of banks lacking any preimage at the specified point was 2,370, 636 and 36 of 10,000 for $B=2,4,8$. The corresponding exact expected counts are 2,474.2, 624.2 and 39.1. The first is a fluctuation of about 2.4 binomial standard deviations. Equispaced counts at the point were 1, 3 and 5 respectively. No practical network claim is based on these analytic examples.

Run review/transport/verify_banks.py with the local Python environment. See bank-protocol.md, bank_summary.json, bank_rows.csv, bank_means.csv and logs/transport_banks.log.
