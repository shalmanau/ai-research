# A fixed residual lattice adds an exact squared-error cost

A static quantized residual path often has more structure than the [finite correction count](translation-budget.md) captures. The correction may lie on a translated grid in each branch. The grid scale imposes an additional squared-error cost. In one dimension a **single** output residual quantizer with finite subtractive shifts achieves the sharp bound, with no arbitrary rearrangement of pieces. This result uses a continuous latent input and ideal real arithmetic. It is separate from tests of machine output reporting.

## Lower bound in arbitrary fixed dimension

Adopt the ordinary same-input RMS assumptions of translation-budget.md, now requiring $DV(x)$ nonsingular almost everywhere for $V=T-\mathrm{id}$. For fixed $B$ and seed $i$, suppose every correction $S_i(x)-x$ belongs to a translate, depending only on the seed, of the rectangular grid $\prod_{j=1}^d\delta_{B,j}\mathbb Z$. Suppose $B^2\delta_{B,j}\to\kappa_j\ge0$ and set $P=\sum_j\kappa_j^2/12$. Let $\limsup B^4\mathbb E\|S_I X-TX\|^2\le D$. Then $D\ge P$ and
$$
\liminf B\,\mathrm{TV}(s_B,q)/C\ \ge\ \Psi_2((D-P)/C). \tag{1}
$$
Under the smooth-convex assumptions of kl-envelope.md,
$$
\liminf B^2D_f(s_B\Vert q)/(C_2 f''(1))\ \ge\
\sup_{\lambda\ge0}\left\{\int F_2(\lambda/r(y)^2)\,d\nu_2(y)-\lambda(D-P)/C_2\right\}-1/12. \tag{2}
$$
These are statements about **the same latent input**, not Wasserstein-only budgets.

To prove this, use the completed square of translation-budget.md for a fixed smooth test regularization and fixed positive $\lambda$. Its shifted residual $V_*$ converges to $V$ in $C^1$ on compact sets, including when the coefficient is divided by $u$ as in (2). For each coordinate $j$, the laws of $V_{*,j}(X)$ converge to those of $V_j(X)$ in TV. In fact the vector laws converge in TV. To see this, cover the nonsingular set with small balls on which the maps are injective with uniformly bounded inverse derivatives for all sufficiently large $B$. Retain a finite subcover of a compact set of arbitrarily high probability. Partition the retained source region into the disjoint parts of these balls in a fixed order, using the whole union of the finite balls. Their boundaries are null. On each bounded part, change of variables, $C^1$ convergence and the inverse function theorem yield density convergence at almost every image point. The excluded boundaries have null images by local Lipschitz continuity. Scheffé's lemma on the finitely many parts and control of the discarded probability give the claim.

The bounded periodic function $\mathrm{dist}(v,\mathbb Z)^2$ has mean $1/12$. Its average under any absolutely continuous scalar density at scale $\delta\downarrow0$ tends to $1/12$ uniformly in translations of the argument, by approximating the density with compact step functions. The TV convergence just proved gives the same assertion for the varying $V_*$. Hence for arbitrary seed-dependent grid offsets,
$$
\liminf B^4\mathbb E\|S_I X-X-V_*(X)\|^2\ge P.
$$
With $V_*=V$ this proves the necessary movement bound. For the perturbed tests, keeping the square in the TV and KL lower bounds adds $\lambda P/C$ or $\lambda P/C_2$, respectively. Passing to the test approximation limit and optimizing in $\lambda$ proves (1) and (2).

## Attainment in one dimension

Assume in addition $d=1$, $T$ increasing and $V$ bounded. These conditions are compatible, for example $T(x)=x+a\tanh x$ for fixed $a>0$. The inverse is globally bi-Lipschitz and smooth, and the derivative of the inverse volume vanishes only at the origin. Use $\delta=\delta_B>0$ with $B^2\delta\to\kappa$. For either objective choose its own perturbed increasing teacher $\widetilde T=\widetilde R^{-1}$ as in the RMS or KL proof, using movement budget $D-\kappa^2/12$. For the proof use fixed smooth approximations before taking the diagonal limit. The student is
$$
\boxed{S_i(x)=x+\delta\left[\left\lfloor
\frac{\widetilde T(x)-x}{\delta}-\frac iB+\frac12
\right\rfloor+\frac iB\right],\qquad i=0,\ldots,B-1.} \tag{3}
$$
All shifts are fixed given the branch. Bounded $V$ gives a finite range of corrections for each $B$. Although (3) is explicit, evaluating $\widetilde T$ may still require a high-precision model.

For each fixed $x$, the reconstruction errors relative to $\widetilde T(x)$ consist of $B$ equally spaced samples on a centered interval of length $\delta$, with a common fractional displacement. Their mean has magnitude at most $\delta/(2B)$ and their second moment is $\delta^2/12+O(\delta^2/B^2)$ uniformly in $x$. The pre-quantization perturbation is $O(B^{-2})$ for each fixed profile approximation. Consequently the scaled squared movement equals the prescribed profile cost plus $\kappa^2/12+o(1)$.

### Counting exact preimages

At output $y$ the combined preimages across all seeds are exactly the points
$$
x\in y-(\delta/B)\mathbb Z,\qquad
\widetilde R(y-\delta/2)\le x<\widetilde R(y+\delta/2).
$$
Indeed $x=y-\delta(j+i/B)$ determines the integer and seed uniquely. The floor rule is equivalent to $y-\delta/2\le\widetilde T(x)<y+\delta/2$. Thus the total multiplicity $n(y)$ is one of the two integers around
$$
L(y)=\frac B\delta\big(\widetilde R(y+\delta/2)-\widetilde R(y-\delta/2)\big)
=B\widetilde u(y)+O(B\delta).
$$
Here $\widetilde u=\widetilde R'$ has a Lipschitz constant bounded at each fixed profile approximation. Also $B\delta=O(B^{-1})$. For large $B$ all outputs are covered since $\widetilde u$ is bounded below. This gives positive student density even in the tails.

Uniformly over incoming $x$, $|x-R(y)|=O(B^{-2})$. The Gaussian ratio $p(x)/p(R(y))$ is between $\exp(\pm K(1+|y|)B^{-2})$ for fixed $K$. Write $z=Bu(y)$. Since $n-z$ is uniformly bounded, direct Taylor expansion yields
$$
\begin{aligned}
B\,\mathrm{TV}(s_B,q)&=\int p(R(y))\tfrac12|n-z|\,dy+o(1),\\
B^2D_f(s_B\Vert q)/f''(1)&=\int \frac{p(R(y))}{u(y)}\tfrac12(n-z)^2\,dy+o(1).
\end{aligned} \tag{4}
$$
For the second identity first restrict to $|y|\le B$. The density ratio equals $1+(n-z)/z+O((1+|y|)/B^2)$ there and the Gaussian moments bound the integrated remainders. Outside this interval the log-growth assumption on $f$, the ratio bound and Gaussian tails give a negligible contribution.

### Why the counts have the correct mean in the limit

Pointwise adjacency alone does not set the proportions of the two integers. A weak identity at the phase scale does. For any test sequence $b_B$ uniformly bounded with $\|b'_B\|_\infty=O(B)$ and $\|b''_B\|_\infty=O(B^2)$,
$$
\int b_B(y)p(R(y))(n(y)-B\widetilde u(y))\,dy=o(1). \tag{5}
$$
Indeed the left side equals $B\,\mathbb E[b_B(S_I X)-b_B(\widetilde T X)]+O(B^{-1})$ by the Gaussian estimate above and its counterpart for $p(\widetilde R)$. Taylor expansion conditionally on $X$ bounds the expectation multiplied by $B$ by $O(B\delta+B^3\delta^2)=o(1)$, using the small **mean** of the errors. This cancellation is essential.

Use the phase profiles of the RMS proof with two temporary regularizations. Smooth $P_c$ by an even periodic mollifier of radius less than $c/3$ when $c>0$, leaving the zero profile at $c=0$ unchanged. Its derivative remains between $-t$ and $1-t$ at every phase $t\in(0,1)$, by the zero first moment of the mollifier away from the seam and the locally linear derivative across that seam. Multiply the primitive, including its centering, by $1-\eta$ with $0<\eta<1$. Then except on the vanishing $O(1/B)$ remainder from the map derivative, $B\widetilde u$ lies between
$$
\lfloor z\rfloor+\eta\{z\}
\quad\text{and}\quad
\lfloor z\rfloor+1-\eta(1-\{z\}).
$$
For each fixed $0<\xi<1/2$ and all sufficiently large $B$, it follows that $n(y)$ is either $\lfloor z\rfloor$ or $\lfloor z\rfloor+1$ wherever $\xi\le\{z\}\le1-\xi$. The exceptional region has limiting $\nu$ and $\nu_2$ measure $2\xi$ by periodic averaging, and the costs in (4) are bounded before multiplication by the integrable weights.

On the two adjacent integers both functions $j\mapsto |j-z|/2$ and $j\mapsto(j-z)^2/2$ have interpolation slope $1/2-\{z\}$. Replacing their values at $n$ by their linear interpolations at $B\widetilde u$ therefore changes the integrals in (4) by the left side of (5), using coefficient $1/2-\{z\}$ for TV and $(1/2-\{z\})/u$ for the smooth loss, up to $O(\xi)$. To apply (5) exactly, replace the sawtooth by a smooth periodic function agreeing on $[\xi,1-\xi]$ and use a smooth compact cutoff in the regular region. The discarded mass can be made arbitrarily small because $n-B\widetilde u$ is bounded, $u$ is bounded away from zero and this region has full measure. Send the compact cutoff to one and $\xi$ to zero after the limit in $B$.

We have thus recovered precisely the formal interpolation objectives of the earlier proofs. Now let the fixed smoothing and damping tend to zero. The first derivatives of the primitives converge in $L^1$ on a period, and the interpolated costs are Lipschitz on the bounded ranges of $n-z$ in question. Movement converges by uniform convergence of the primitives. The patch and profile diagonal argument gives simultaneous convergence of the prescribed movement and the selected objective. This proves sharpness of (1) or of (2) in one dimension. The two objectives can require different spatial choices of the perturbation. Both KL directions use the same choice.

## Implication for a shared last projection

Suppose a residual generator has $L$ steps with a common time-independent final matrix of integers $W_{aj}$ and fixed row scale $\gamma_a$. Suppose each velocity reads a fixed activation scale $\Delta$ times a vector of integer codes minus input-independent offsets fixed by the seed, plus an input-independent bias. Use exact real additions with a uniform step $1/L$ and a high-precision identity skip. Then in coordinate $a$, the complete correction lies in a fixed seed translation of the grid of step $|\gamma_a|\Delta/L$. A common divisor of the integer row can increase the actual step. If code magnitudes are bounded by $M_w,M_a$ and width is $h$, there are at most $1+2LhM_wM_a$ distinct integer sums per coordinate. These are immediate algebraic consequences of the tied projection. They apply neither to arbitrary varying scales nor to rounded state accumulation.

The lower bound demonstrates a cost of grid spacing even when the number of phase shifts grows. It does not imply the multidimensional architecture attains the bound. Formula (3) quantizes a **single final residual**, with a deliberately selected smooth target. A composition of independently shifted internal quantizers can have quite different multiplicities. Finite-precision reporting further changes the law.
