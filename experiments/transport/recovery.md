# T8. Record-level lower bounds for the probability of a finite release

Consider latent density $p$ and a discrete reported cell $B$ of finite volume $v$. Draw $Y$ uniformly in its real bin, and write $q_c>0$ for an externally specified density scale. We use the density of the continuous, unquantized sampler at the reported representative. This fixes a unit of probability $v q_c$. It does not require the assumption that density is constant on the cell. The formulas provide lower estimators for $s_B/(v q_c)$, not estimates of the probability of a continuous point. All claims treat the rounded Gaussian as induced by an ideal continuous latent, not a particular Gaussian PRNG.

## Subtractive quantization

Draw the independent rank table $J$ of [T3](finite_dither.md). Let $W_J$ be the invertible real noisy proxy and $G_J$ the actual finite program using rank permutations within each quantizer. Put $Z=W_J^{-1}(Y)$ and
$$
L=\mathbf1\{G_J(Z)=B\}\frac{p(Z)}{q_c|\det DW_J(Z)|}.
$$
For each rank table change variables from $Y$ to $Z$. The integral includes only latents with both the proxy in the cell and actual program reporting that cell. Thus $E L\le s_B/(v q_c)$ after averaging over ranks. The original deployed offsets vary across latents in this representation. Conditional on each latent the rank-to-offset map is a permutation by successive conditioning. Therefore it is legitimate to average before concluding anything about those deployed offsets. The actual offset codes on a given path can be recorded and replayed.

## Stochastic rounding, including triangular dither

Fix a full path $C$ of integer activation codes, including the hidden codes. Given a path, the increments $a_i(C)$ are fixed binary32 vectors, independent of the continuous seed. Write $A(C)=\sum_i a_i(C)$ where the sum in the mathematical translation is real. It may also be *any* deterministic approximation thereof based only on the path. Set $Z=Y-A(C)$. Let $\pi(C\mid z)$ be the probability of drawing this code path under the deployed stochastic program when the continuous seed is $z$. This includes the actual rounding of $z$ and all subsequent binary32 additions. Write $G_C(z)$ for the report obtained by replaying the increments. For any proposal $\nu(C\mid Y)$, with $C$ drawn from that proposal, use
$$
L=\mathbf1\{G_C(Z)=B\}\frac{p(Z)}{q_c}
\frac{\pi(C\mid Z)}{\nu(C\mid Y)}.
$$
After cancellation of the proposal probabilities integrate at each fixed $C$. The map $y\mapsto z=y-A(C)$ has unit Jacobian. The resulting integral is bounded by the deployed probability of reporting $B$ via $C$ divided by $v q_c$, as it may omit part of the preimage. Sum over paths. **No coverage assumption on the proposal** is needed for the lower bound. Path and proposal likelihoods use code probabilities after clipping, summing all raw outcomes merged into the observed code.

Our proposal starts with $y$ and proceeds backwards. At step $i$ take the smooth weight-only inverse of this single Euler step at the current query, rounded to binary32. Sample the state code under the relevant 16-bit kernel there. Sample both hidden code layers in ordinary forward order exactly as in the actual program, and subtract their fixed increment to produce the preceding query. Every actual hidden conditional probability cancels the proposal counterpart because those probabilities depend on the entering code only. Replay from $Z$ is required to evaluate all **actual** incoming-state probabilities, the final report and a witness of a feasible sequence of random ranks. A zero actual state probability means zero credit. A product of nonzero probabilities can still be tiny.

## Post-output Gaussian

Take a finite static program $G_0$ up to its binary32 output. Add independent Gaussian noise with standard deviation $\sigma=.01$ before converting back to binary32 and reporting. With $W$ the smooth weight-only proxy, $E\sim\mathcal N(0,I)$, set $Z=W^{-1}(Y+\sigma E)$. The proposal density at $z$ given $y$ is $\phi_\sigma(W(z)-y)|\det DW(z)|$. Therefore
$$
L=\mathbf1\{\operatorname{report}(\mathrm{fl}_{32}(Y))=B\}
\frac{p(Z)\phi_\sigma(Y-G_0(Z))}
{q_c|\det DW(Z)|\phi_\sigma(W(Z)-Y)} .
$$
Changing variables in $Z$ gives an integral over all latents but only real noise outcomes within the bin that also hit after rounding. This proves the lower property. The Gaussian control has full mathematical support, even though a finite bank can fail to certify appreciable mass.

## Statistical interpretation

For each of these nonnegative weights $L$, $s_B/(v q_c)\ge E L\ge \frac12P(L\ge1/2)$. Any additional rejection based on the realized trial reduces the last probability, so it remains a valid lower test. Compute the probability lower bound by a binomial exact interval as fixed in the [protocol](recovery_protocol.md). Counting replays alone proves support for a discrete-code program whose Gaussian input preimage includes a nonempty binary32 rounding cell. The stronger lower bounds depend also on smooth numerical inversion, probabilities, bin sampling and change of variables. Floating-point approximations are audited separately. No implication goes in reverse from a failed certificate to small or zero mass.
