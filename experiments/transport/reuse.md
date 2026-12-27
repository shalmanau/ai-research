# T5. What can break when a dither table is reused?

A proposed multi-layer limit theorem extending the boost team's one-grid local coverage formula. The finite-resolution consequences still need tests. The analysis is for a **fixed** network as the mesh shrinks, with the same base weights, continuous residual state and unclipped grids. A bounded interval of activations can use finite grids on any given compact. Saturation needs a separate tail argument. We do not introduce dithering, stochastic rounding, periodization, or the Fourier criterion for lattice tilings.

## Smooth graph and three quantizers

Use column vectors. Let $X$ have continuous density $p$ on $\mathbb R^d$, and let $a(x)\in\mathbb R^m$ be the clean internal signals in topological order, with
$$
a=F(x,a),\qquad T(x)=G(x,a(x)).
$$
The $j$th coordinate of $F$ uses entries strictly earlier than $j$. Assume $F,G$ are $C^2$, $T$ is a diffeomorphism and $G_x$ is invertible along the clean graph. In particular $G$ can be an identity skip plus a function of codes only. An arbitrary fixed positive mesh shape per activation can be absorbed in the scaling of the corresponding $a_j,F_j$ and downstream weights. The common spacing below is $h$.

The activation codes live at $v=h(n-\beta)$ for integers $n$, with a shift $\beta\in[0,1)^m$. For given $x$, the probability of choosing $v$ is
$$
K((v-F(x,v))/h),\qquad K(u)=\prod_j K_j(u_j).
$$
Take either nearest rounding, with $K_j$ the unit centered box (a consistent half-open convention), or ordinary unbiased stochastic rounding, with $K_j(t)=(1-|t|)_+$. The latter uses independent rounding draws at each activation. The joint probability is correct by the chain rule, since $F_j$ only uses earlier realized values. Report $G(x,v)$. The nearest rule with independent uniform $\beta$ and offset subtraction in $v$ is classical subtractive dither. The nearest and stochastic rules with $\beta=0$ are the static and stochastic nearest-neighbor controls.

Write, along the clean graph,
$$
A=G_x,\qquad C=G_a,\qquad B=F_x,\qquad H=F_a,\qquad
M=I-H+B A^{-1} C .
$$
$H$ is strictly lower triangular. By implicit differentiation and the determinant lemma,
$$
DT=A+C(I-H)^{-1} B,\qquad |\det M|=|\det DT|/|\det A| .
$$
Thus $M$ is invertible. Define the probability density on the $m$-torus
$$
R_x(t)=|\det M(x)|\sum_{n\in\mathbb Z^m} K(M(x)(n-t)).
\tag{1}
$$
This torus lives in the space of **all activations**, not just the input dimension. Its dimension may exceed $d$ by several orders of magnitude.

## Local likelihood ratio

Let $q$ denote the density of $Q=T_\#P$. On compact input sets and for sufficiently small mesh the quantized branch $G_x$ remains invertible. If desired truncate $P$ by a continuous compact cutoff, without renormalizing. For the resulting laws write $s_{h,\beta}$ for the output density and $q$ for the correspondingly truncated teacher. Then
$$
\int_{[0,1)^m}\!\!\int \left|s_{h,\beta}(y)-q(y)R_{T^{-1}y}(a(T^{-1}y)/h+\beta)\right|\,dy\,d\beta=o(1).
\tag{2}
$$
With uniform shifts this statement requires **no** joint nonresonance, no generic perturbation of trained weights and no independence of clean activations. It is an integrated deterministic expansion, not a law for batches with arbitrary joint shifts.

**Proof.** Take $y=T(x)$ in the compact output neighborhood containing all possible reports from the truncated source. All norms and inverse norms below are bounded on an enlarged compact. Any contributing $z$ with $G(z,v)=y$ has $v=a(z)+O(h)$ by induction over the graph (compactly supported kernels), hence $T(z)=y+O(h)$, $z=x+O(h)$ and $v=a(x)+O(h)$. For every such candidate $v$, the implicit function theorem for $G(z,v)=y$ gives a unique nearby root. Neighborhoods can be made uniform here by compactness, continuity and uniform bounds on $G_x^{-1}$ and second derivatives. For example, the root equation preconditioned by $G_x(x,a(x))^{-1}$ is a contraction in a fixed small ball, maps it into itself for sufficiently small $h$, and all contributing roots lie in that ball. Finitely many lattice offsets per $x$ need be included, with a bound independent of $h,\beta$. Include all offsets for which the leading kernel could be nonzero too, using bounded $M^{-1}$.

Put $u=n-a(x)/h-\beta$. Then
$$
z=x-hA^{-1}C u + O(h^2),\qquad (v-F(z,v))/h=M u+O(h).
$$
For fixed $\beta$ the area formula sums the branch weights
$p(z)K((v-F(z,v))/h)/|\det G_x(z,v)|$. The smooth factors converge uniformly to $p(x)/|\det A|$ (uniform continuity suffices for $p$). A triangular kernel is Lipschitz. For a box kernel, discrepancies can arise only when $M u$ lies within $O(h)$ of a face of the unit cube in a bounded region. On averaging over $\beta$ and summing over $n$, the total Lebesgue measure of those regions is $O(h)$ uniformly on the compact by invertibility of $M$. The limit is $p(x)R_x(a(x)/h+\beta)/|\det DT(x)|$, proving (2). For arbitrary densities one can first approximate in $L^1$ by continuous compactly supported densities. Both actual laws contract $L^1$ discrepancies and the integrated leading density has unit mass in the shift variable for each $x$.

If the image of $a(X)$ has no integer resonances in the following sense, we can also drop the shift average in (2) for compact truncations, even with $\beta$ varying with $h$:
$$
\text{for all }0\ne k\in\mathbb Z^m,\quad k^\top a(X)\ \text{has an absolutely continuous law}.\tag{NR}
$$
In this case $(X,a(X)/h\bmod1)$ tends weakly to $(X,U)$ with $U$ independent uniform on the torus. This follows by the Riemann–Lebesgue lemma for each nonzero character against any bounded test of $X$ and approximation by trigonometric polynomials. A varying shift is handled by taking convergent subsequences on the compact torus. Box-face discontinuities have measure zero in the limiting joint law. The same argument applies to the near-boundary errors above by first bounding them with fixed closed boundary neighborhoods and then shrinking those neighborhoods. It suffices to test compact regions against Lebesgue measure on which $p$ is bounded below, or argue directly with the weights $p(x)$ in the expansion. (NR) is **not automatic**. Redundant channels, constant coordinates and integer relations among exact stored parameters can invalidate it. Uniformly shifted conditional comparisons below do not need (NR).

## Exact static and stochastic limits

Put $L_K=E_X[\frac12\int |R_X(t)-1|\,dt]$. Then
$$
E_\beta\,\mathrm{TV}(S_{h,\beta},Q)\to L_K.
$$
This follows immediately from (2) by the triangle inequality and translation invariance of Haar measure. For full unbounded inputs the expression is for probability measures, using the cutoff approximation (even if a far branch is singular). Under (NR) it also holds without the expectation at any fixed or varying deterministic shift. In particular it applies at zero shift under that extra assumption. The Fourier coefficients for the all-nearest and all-stochastic choices are, with $\operatorname{sinc}(s)=\sin(\pi s)/(\pi s)$ and value 1 at zero,
$$
\widehat R_x(k)=\widehat K(M^{-T} k)
=\prod_{j=1}^m \operatorname{sinc}\big((M^{-T} k)_j\big)^r,\quad
r=1\ \text{or}\ 2 .
\tag{3}
$$
The formula integrates over one period, unfolding the sum to all of $\mathbb R^m$ and changing variables. The stochastic density is the self-convolution on the torus of the nearest one. It gives no larger limiting TV by contraction and has **exactly the same zero-error condition**, namely that for every nonzero integer $k$ at least one entry of $M^{-T}k$ is a nonzero integer, at $P$-almost every $x$. Independent unbiased stochastic rounding need not fix a full-law defect.

## One record versus two, without any genericity condition

Let the hidden shift table $\beta$ be uniform on $[0,1)^m$. Write $\bar S_h=E_\beta S_{h,\beta}$, $P^{\rm shared}_{h,b}=E_\beta S_{h,\beta}^{\otimes b}$, $P^{\rm fresh}_{h,b}=\bar S_h^{\otimes b}$. Latents are iid and independent of all shifts. Any other rounding coins are independent across records. One-row laws are identical in both schemes. Equation (2) gives $\mathrm{TV}(\bar S_h,Q)\to0$ because for each $x$ the average of (1) is one.

Consider a nonzero integer frequency $k$, and let $c_k(x)$ be (3), a real number. Use the bounded, output-only complex statistic
$$
f_h(y)=\operatorname{sgn}(c_k(x))\exp(-2\pi i k^\top a(x)/h),\quad x=T^{-1}y .
$$
No shift table is supplied to the statistic. Put $\mu_h(\beta)=E_{S_{h,\beta}}f_h$. Then
$$
\int e^{-2\pi i k^\top\beta}\mu_h(\beta)\,d\beta
\longrightarrow m_k= E_X |c_k(X)|.
$$
Indeed, the $k$th shift coefficient of the leading factor in (2) is $c_k(x)\exp(2\pi i k^\top a(x)/h)$, canceling the oscillations exactly. Uniformly bounded functions can be integrated using (2) even when they depend on $h$, and tail cutoffs cost at most omitted probability. Thus Parseval or Cauchy–Schwarz gives $\liminf_h E_\beta|\mu_h-E_\beta\mu_h|^2\ge m_k^2$. The bounded real pair statistic $\operatorname{Re}(f_h(Y_1)\overline{f_h(Y_2)})$ has expectation difference between shared and fresh **equal to that variance** by conditional independence. It follows that
$$
\boxed{\liminf_{h\downarrow0}\mathrm{TV}(P^{\rm shared}_{h,2},P^{\rm fresh}_{h,2})
\ge \tfrac12\sup_{k\ne0}m_k^2.}
\tag{4}
$$
This remains valid with $Q^{\otimes2}$ in place of the fresh law. The supremum is positive whenever $L_K>0$ by uniqueness of Fourier coefficients and countability of the lattice. Conversely if $L_K=0$, tensorization and convexity give convergence to $Q^{\otimes b}$ for every fixed $b$, even with a shared table. **Consequently two-record convergence, convergence for every fixed batch size, and zero average conditional error are equivalent.** Marginal convergence alone always holds in this setting. The dichotomy does not need (NR).

A finite-resolution observation is independent of these regularity assumptions. For any hidden table and any measurable feature vector of norm at most one, sharing rather than redrawing the table changes the mean inner product on two records by the variance of the conditional mean. This gives a valid TV lower witness equal to half the variance at **any** precision. A large conditional TV alone need not make a particular first-harmonic detector useful at that precision.

## Multiple records under nonresonance

For fixed $b$ under (NR), the exact limiting TV to the fresh law is
$$
\frac12 E_{X_1,\ldots,X_b}\int_{(\mathbb T^m)^b}
\left|\int_{\mathbb T^m}\prod_{i=1}^b R_{X_i}(t_i+\beta)\,d\beta-1\right|\,dt.
\tag{5}
$$
Work first with a compactly supported input. Replace each conditional density in the product by (2), telescoping. The remaining factors have uniformly bounded $L^1$ norm on the compact, so the integrated error vanishes. The limit follows by joint equidistribution for independent $X_i$ and continuity off the previously described null boundaries. In fact integration over $\beta$ smooths the box jumps, by bounded convergence on each compact. Truncation on the actual laws costs at most $b$ times the tail probability. For the limiting experiment the corresponding assertion follows from each $R$ integrating to one in its own $t_i$ variable, so truncate before passing to the limit.

If $L_K>0$, choose any $m_k>0$. In the limiting experiment one observes pairs $(X_i,t_i)$ with clean $X_i$ from $P$ and joint conditional density $\prod_i R_{X_i}(t_i+\beta)$ in the shared case, versus independent uniform $t_i$ in the fresh case. Average $\operatorname{sgn}(c_k(X_i))\exp(-2\pi i k^\top t_i)$ across records and threshold its absolute value at $m_k/2$. Its expectation before taking the absolute value has magnitude $m_k$ for every shared shift and zero for fresh shifts. Each mean-square error is at most $1/b$. Hence (5) is at least $1-8/(b m_k^2)$ and tends to one as $b\to\infty$. Projection onto any fixed number of coordinates shows that for **any** sequence $b(h)\to\infty$ the shared-versus-fresh TV tends to one under (NR) if $L_K>0$. No bound uniform in network depth or dimension on the required sample size is asserted.

## Computational form

For probing individual coordinates there is no need to construct the $m\times m$ matrix $M$. The inverse is
$$
M^{-1}=(I-H)^{-1}-(Da)(DT)^{-1}C(I-H)^{-1},\qquad
Da=(I-H)^{-1}B .
$$
Thus the row $k^\top M^{-1}$ can be obtained by backpropagating $k^\top a$ through the activation graph while holding the final output fixed. One solves one $d$-dimensional tangent system and treats the resulting multiplier as a constant for this backpropagation. For a finite time-stepping flow the system can alternatively be solved by pulling back through individual steps. The feature still needs an accurate inverse and a known teacher. Neither QMC-like equidistribution at a deployment bit width nor detectability on unknown black-box networks follows from this asymptotic argument.
