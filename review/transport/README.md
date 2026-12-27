# Independent audit of fixed-seed multiplicity and activation dithering

Reviewed 27 December 2026 UTC. This mathematical derivation uses the investigator's two statements and the H8a architecture. I did not consult the transport implementation or any T2 outcomes before deriving the upper bound. The review does not certify any numerical run.

| Input | SHA-256 at review |
|---|---|
| transport/protocol.md | b3e4b680c9b2b206c976ee4e3fc26976004a2ef59b2393097a7ffb0b00c6b715 |
| transport/multiplicity.md | 3c35ccaf7b8ca2e6dcc9f989c74ca219c4aa710ab28b745882dd68b3357e2370 |
| boost/experiments/H8/protocol.md | 90c91efc48b5b318355ff201a0bb53d7c50ac71cefcc08f56e9dd8c9cbb81977 |

## T1 verdict

The statements in multiplicity.md are valid under their stated order of limits. The finite bound follows also by observing that $F$ is superadditive on the nonnegative axis, 1-Lipschitz and nondecreasing. To see superadditivity, use the sum of any two maximizing integers as a feasible integer and apply subadditivity of positive part to their shortfalls. Thus $\sum_jF(v_j)\le F(\sum_jv_j)\le F(\lambda q)+(\sum_jv_j-\lambda q)_+$. Pass to countably many terms by continuity. The area formula with strictly positive branch Jacobians almost everywhere supplies the student density. One removes exceptional input sets before counting preimages. The lattice anchor and the mixing coefficient must be common functions of the output for all preimages of that output.

For fixed $B$, the limiting testing loss follows by bounding a hinge below at the points $j/z$ with affine minorants, where $z=BD/J$. The slope between the adjacent points about 1 lies in $[0,1]$ and yields the interpolating height at 1. At an integer $z$ it suffices to take either adjacent slope. For a measurable limiting $D$, take both slope and log-anchor equal to continuous functions on a common compact of teacher probability $1-\epsilon$ by Lusin and Tietze. The normalized first weight tends to one relative to the extended anchor on this event, in probability restricted to the event, and all normalized terms are bounded. Control the exceptional expectation by $(1+\lambda)\epsilon$, then shrink $\epsilon$. No convergence of a discontinuous optimizer evaluated on student samples is required. The centered hinge representation for convex losses assigns the kink at 1 to the increasing hinge. At zero the decreasing hinges increase monotonically as the argument decreases and the increasing hinges vanish. Lower semicontinuity and convexity give endpoint equality. Reverse KL diverges in the limit when $\Pr(BD/J<1)>0$.

The microcube construction is valid for unrestricted finite partitions with a common nonsingular linear part. The ignored strips need not land outside the allocated target. Their total mass alone bounds their effect on a testing loss. It matters that only infima of limiting losses are claimed, with no bound on table size. On a compact, approximate source and target by their means on matched macro regions and then take the fine mesh to zero. Uniform continuity handles the next macro limit. Atoms in $U=D/J$ preclude general use of the $1/6$ constant. The example with probabilities $1/3,2/3$ has respective weighted multiplicities $4/3$ for both proposed slot patterns and each branch averages $4/3$. It really can eliminate the equal-weight obstruction. Adaptive use of at most $b$ independent unbiased bits can always be padded to a uniform seed on $2^b$ outcomes when the branch maps obey the other assumptions. A bound on the number of atoms at each input does not imply such a representation.

One important additional result is in [growing-seed.md](growing-seed.md). There is a sharp distinction between holding $B$ fixed through the approximation limit and letting it grow simultaneously with approximation. The leading constant can fall from $1/6$ to $1/8$ at same-input displacement of order $B^{-2}$ even for a smooth positive Gaussian source and piecewise translations.

## T2 upper certificate, derived by a common submeasure

Let a scalar quantizer have step $\Delta>0$, index cap $M$, $U$ uniform on a centered interval of length $\Delta$, and reconstruction
$$
\Delta\,\mathrm{clip}\!\left(\mathrm{round}((h+U)/\Delta),-M,M\right)-U .
$$
Without index clipping the residual $E=\Delta\,\mathrm{round}((h+U)/\Delta)-U-h$ is conditionally uniform on a centered interval of length $\Delta$ at every input $h$. This is translation modulo a grid followed by reflection, preserving Lebesgue measure. Given $h$ and a fresh such $E$, reconstruct
$$
k=\mathrm{round}((h+E)/\Delta),\qquad U=k\Delta-h-E.
$$
Apart from null ties this is the inverse coupling. Exact agreement with $h+E$ holds if $|k|\le M$, equivalently $|h+E|<(M+\tfrac12)\Delta$ away from endpoints. This checks overflow of the rounded index. A cap on the raw input before dithering or a cap on reconstruction after subtraction would impose additional events. When $|h|\le M\Delta$ the standard index clip cannot change the result except on null ties. In particular the bounded tanh activations with unit caps never overload under this convention.

Use fresh independent errors for every scalar, layer and time step. Conditional uniformity gives independence inductively even when the activation is itself random. Before the first overflow the actual and ideal paths agree. They can diverge afterwards. Let $G_e(x)$ mean all such index tests pass along the smooth path formed by adding the fixed errors $e$ to the state input and both hidden activations inside each residual branch. Other implementation clips or saturations must be included if present. Fixed scales are required. The residual skip remains unquantized.

For fixed errors the unbounded smooth path defines $V_e$. Each step has form $z\mapsto z+v_e(z)/24$. If the product of the three **quantized weight** spectral norms is below 24, every residual increment is a strict contraction, uniformly over all shifts. Banach inversion and the inverse function theorem yield a global diffeomorphism. The determinant $D_e(x)=|\det DV_e(x)|$ differentiates the smooth path with fixed additive errors. It is not the almost-everywhere determinant obtained by differentiating a fixed vector of original grid shifts. The latter corresponds to a different conditional law.

For each $e$, the image of $p(x)\mathbf1_{G_e(x)}\,dx$ by $V_e$ has density
$$
g_e(y)=\mathbf1_{G_e(V_e^{-1}y)}p(V_e^{-1}y)/D_e(V_e^{-1}y).
$$
Averaged over $e$ this is a submeasure of the actual clipped output law $L$. Thus the overlap of $L$ and the teacher is at least $\int\min(q,\mathbb E_e g_e)$, which by concavity is at least $\mathbb E_e\int\min(q,g_e)$. Change variables in the latter integral. With independent $X\sim p$ and $E$ as above,
$$
\boxed{\mathrm{TV}(L,Q)\le
\mathbb E\big[1-\mathbf1_{G_E(X)}\min\{1,q(V_EX)D_E(X)/p(X)\}\big].}
$$
This holds even if the remaining clipped mass contains atoms. The per-draw charge is exactly 1 on an overload path and $(1-q(V_EX)D_E(X)/p(X))_+$ otherwise. A stable expression on good paths is $-\mathrm{expm1}(\min(0,\log q+\log D_e-\log p))$. It is generally invalid to cap a sum of two independent upper-bound contributions at one **per draw** without the common-submeasure argument. The true teacher density is required. A numerical inverse needs its own error accounting.

### Failure modes and controls

- A single dither shared by different neurons does not yield independent additive errors. Repeating the same scalar input twice produces two identical errors, concentrated on a diagonal. Even a fresh common shift per layer is insufficient for the product-uniform proof. Sharing a complete set of independent draws between two models as a Monte Carlo coupling is different and preserves each model's marginals.
- Finite random bits cannot replace continuous dithers in this argument. For a fixed finite grid-shift vector and static scales, the complete student is piecewise a translation of the original continuous latent input, with determinant 1 on each branch. The T1 lower bound applies with the **total** independent seed cardinality. A computer with a finite latent support has TV one against any continuous teacher. An ideal-real theorem and a numerical calculation are separate claims.
- For a conventional Gaussian output control, the triangle bound using Gaussian shift TV and smoothed teacher TV is valid but allows individual contributions up to two. A one-unit alternative below may be useful for variance. It is a postprotocol idea.

Let $S$ be any same-input student and $\phi$ the Gaussian noise density. For $E\sim\phi$ independent, put $Y=T(X)+E$ and $J=|\det DT|$. A subdensity of the noisy student is $\int p(x)\min\{\phi(y-S(x)),\phi(y-T(x))\}\,dx$. Equivalently it is the average over $e$ of the translated teacher density times $\min\{1,\phi(Y-S(X))/\phi(E)\}$. Repeat the overlap argument to obtain
$$
\mathrm{TV}(\mathcal L(S(X)+E),Q)\le
\mathbb E\left[1-\min\left\{1,\frac{\phi(Y-S(X))}{\phi(E)},\frac{q(Y)J(X)}{p(X)}\right\}\right].
$$
The charge is the maximum of the two one-sided deficits and therefore no greater in expectation than their sum, the conventional triangle upper bound. This requires neither a smooth student nor a student density.
