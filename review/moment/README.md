# T6 independent review

The T6 small-mesh upper bound at commit 1489012 is supported. Both powers are sharp over the stated mesh schedules. The key distinction is between the grid that chooses the residual input and the internal rounded sites. A deterministic hidden site can be retained if its resolution is fine enough. Finite randomness at the state interpolator is a separate issue. The extensions are proposed mathematical results requiring priority and independent review.

| Note | Finding |
|---|---|
| [Provenance](provenance.md) | Exact reviewed version, before seeing other analyses |
| [Upper audit](audit.md) | Valid in the small-mesh regime with fixed site scales. A literal all-mesh assertion fails. A weak-derivative proof replaces the spline strip argument. |
| [Sharpness](sharpness.md) | For $f(x)=ax$ and meshes following the deterministic dilation, $N^{r-1}\mathrm{TV}\to a^r$. One nonlinear hidden computation gives both matching mesh powers. |
| [Partial randomization](partial-randomization.md) | Sharp hidden resolution exponent for any state order $R$ and conditional moment order $k$. At $R=3$ the scales are $h^3,h^{3/2},h$ for deterministic, ordinary stochastic and three-code sites respectively. |
| [Hidden support](hidden-support.md) | Exactly $\binom{m+R-1}{R-1}$ atoms suffice in the worst case to preserve the hidden moments. The count is generically necessary for those constraints. Pairwise-independent words suffice per parallel layer for $R=3$. |
| [Finite state](finite-state.md) | Midpoint probability discretization to $M$ outcomes at ordinary stochastic state sites adds at most $O(\sqrt{N\log(eM)}/M)$, with worst-case obstruction of order $\min(1,\sqrt N/M)$. |

## Numerical checks

The [validation protocol](validation-protocol.md) was fixed before numerical outcomes. Run the following in the repository with NumPy 2.3.5 and SciPy 1.17.0.

~~~bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python review/moment/verify.py
~~~

All five spline-order checks passed. The largest numerical order-$r$ moment discrepancy for the constant lower moments was below $10^{-15}$. The one-step uniform Fourier formula matched direct quadrature within $4.22\times10^{-15}$. All 18 finite-state cases passed. The largest sawtooth coefficient discrepancy was $1.42\times10^{-16}$ and the largest relative departure of the leading forcing from one was $7.82\times10^{-5}$. See [spline integrals](splines.csv) and [finite-state cases](finite.csv).

For the phase calculation, the Fourier expansion of $P e_\ell$ at integer $k$ has coefficient $\mathrm{sinc}(\ell(1-\rho)-k)^r$ by the same periodization as the one-step uniform calculation. Symmetry permits pairing positive and negative frequencies. The scaled source at the zero column is computed using the exact uniform identity to avoid cancellation. With cutoff $K=128$, the absolute tail of one row is at most
$$
\min\left\{1,\,
\frac{2|\sin(\pi\ell\rho)|^r}{\pi^r(r-1)(K-\ell(1-\rho))^{r-1}}\right\}.
$$
The second bound comes from integrating the decreasing power tail. The bound by one follows from $\sum_{k\in\mathbb Z}\mathrm{sinc}^2(x-k)=1$, for example by Parseval on the unit interval. At iteration $j$ every omitted nonzero phase coefficient divided by $N(a/N)^r$ is bounded by $2j/N$ using the TV contraction and identity (1) in sharpness.md. Propagate the truncation bound by the absolute matrix plus that omitted term. These bounds cover spectral truncation in ideal arithmetic, not roundoff or any independent generator measurement.

At $N=4,096$, across orders two through six the largest deviation from the limiting normalized first and second modes was .00308 and the largest corresponding truncation bound was .0000134. The predicted first mode is +1 for all orders and the second is $(-1)^r$. All 20 [propagation cases](phase.csv) met the registered diagnostics, subject to the gate applying only to the last level. Raw status is in [checks.json](checks.json). These calculations check proof identities and finite numerical behavior. They cannot establish practical effects on a trained model.
