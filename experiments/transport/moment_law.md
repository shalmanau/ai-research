# T6. Strong distributional convergence of random activation rounding

A proposed result for residual generative samplers. It compares with the unquantized **finite-step** sampler. It does not improve the order of the underlying ODE solver. This analysis uses classical centered B-splines, nonsubtractive dither and moment identities. The proposed contribution is a strong law and sharp rates for the composed, quantized residual transport. Priority and proofs remain under review.

## Statement

Let a fixed physical time interval of length at most $L$ be divided into steps of lengths $\delta_i>0$ with maximum $\delta$ small. The teacher composes
$$
T_i(x)=x+\delta_i f_i(x),\qquad x\in\mathbb R^d.
$$
The initial law has a compactly supported $C^r$ density for some integer $r\ge2$. Assume the $f_i$ are uniformly $C^{r+1}$ on the relevant region, globally Lipschitz with a common constant, and bounded at the origin. Let each $f_i$ be computed by a smooth finite graph with a common bound on size and smoothness. More precisely, substituting additive errors $e$ for each internal quantization gives a function $F_i(x,e)$ with $F_i(x,0)=f_i(x)$, with uniform derivative bounds up to at least order $r+1$ on compact input sets and a neighborhood of $e=0$.

For a centered unit box $\kappa$ let $K_r=\kappa^{*r}$ be its $r$-fold convolution. To quantize a scalar $v$ on a mesh $b$, put
$$
P(Q_b(v)=b(n-\beta))=K_r\!\left(v/b+\beta-n\right),\quad n\in\mathbb Z .
$$
Here $\beta$ is a fixed grid shift and can be zero. The same quantizer results from adding $r-1$ independent uniform half-width $b/2$ perturbations and rounding to nearest on that grid, **without** subtracting the perturbations. Equivalently a single random variate can be used to select among at most $r$ neighboring grid values. $r=2$ is ordinary unbiased stochastic rounding. $r=3$ uses the classical triangular dither distribution before rounding.

At each step retain the continuous state in the residual skip. Quantize its copy going into the branch coordinatewise as above, with step $0<h_i\le h\le h_0$ and arbitrary fixed grid translations. Evaluate the hidden network on this rounded vector with fresh quantizers of the same order, possibly with different fixed steps per site and time, bounded by $C h_i$. The velocity resulting at input code $q$ is denoted by $V_i(q)$. The update is
$$
S_i(x)=x+\delta_i V_i(Q_{h_i}(x)).
$$
The conditional law of $V_i(q)$ depends only on the code and step. All scalar random draws are fresh, including within a step. Static weights and smooth activation functions are the same in both networks, so this covers quantized weights held fixed across the comparison. The conclusion also allows fixed diagonal input scales bounded above and below relative to $h_i$ by changing coordinates per step.

Fix $h_0>0$ small enough for all activation errors to remain inside the smoothness neighborhoods on the relevant compact sets. The temporal and spatial upper cutoffs can be selected independently. A statement uniform over arbitrarily large individual meshes would be false, as shown in the [independent review](../../review/moment/audit.md). For approximations of noncompact inputs we assume regularity on every required compact.

**Proposed theorem.** For the two final laws, uniformly in the offset grids and in the ratio of the state mesh to the time step,
$$
\boxed{\displaystyle
\mathrm{TV}(\mathcal L(S_N\circ\cdots\circ S_1(X)),
            \mathcal L(T_N\circ\cdots\circ T_1(X)))
\le C \sum_i\big(\delta_i h_i^{s_r}+\delta_i^r\big)
\le C L (h^{s_r}+\delta^{r-1}),
\quad s_2=1,\ \ s_r=2\ (r\ge3).}
\tag{1}
$$
In particular, at unit time the order is $h+1/N$ for ordinary stochastic rounding and $h^2+1/N^2$ for the three-code quantizer. There is no genericity, no smallness requirement on $h/\delta$ or $\delta/h$, and no assumption on joint arithmetic relations between layers. The constants can depend strongly on dimension, width and derivative bounds. This theorem concerns ideal arithmetic with unclipped codes. A clipping probability along the coupled student trajectory can be added directly. It does not transfer unmodified to floating-point state updates.

## Why a higher-order nonsubtractive dither changes TV

The crucial point is that the **preimage weights** interpolate. Small movement of each generated sample or an unbiased velocity alone does not control TV. For $r\ge2$,
$$
\sum_{n\in\mathbb Z}(n-t)^a K_r(t-n)
$$
is independent of the phase $t$ for integers $0\le a\le r-1$. Indeed the nonzero integer Fourier coefficients are proportional to derivatives of order $a$ of $\operatorname{sinc}^r$ at nonzero integers, which vanish. The finite sum is continuous and periodic, so its only term is the average, the corresponding moment of the sum of $r$ centered unit uniforms. In particular mass is one, the mean error is zero, and for $r\ge3$ its variance is $r b^2/12$. The same constant moment property holds for the **joint** errors at the hidden sites up to total degree $r-1$. For a monomial, condition on all prior sites at the last site with a nonzero exponent. Its conditional moment is a constant, so the argument iterates backwards. This uses fresh randomness and fixed steps.

In the quadratic case write $u=v/b+\beta-\mathrm{round}(v/b+\beta)\in[-1/2,1/2]$. The probabilities of the nearest grid code and its two neighbors are
$$
p_0=3/4-u^2,\qquad
p_{+}=(1/2+u)^2/2,\qquad
p_{-}=(1/2-u)^2/2.
$$
The conditional variance $b^2/4$ is minimal among unbiased grid quantizers with phase-independent variance. At a midpoint every grid value has squared distance at least $b^2/4$. The three probabilities also follow directly by matching mass, mean and this variance on those three codes. The quantizer and the variance property are classical. The second-order distributional result below uses only the induced probabilities, not how the random numbers are produced.

## Proof of (1)

**Uniform reference regularity.** Each $T_i$ is a diffeomorphism for small enough $\delta$ by contraction. Its inverse differs from identity by $O(\delta_i)$ on relevant compact sets in all derivatives through order $r+1$. This follows by implicit differentiation of the inverse equation, using the bounded inverse of $I+\delta_i Df_i$. Products of the first derivative bounds $1+C\delta_i$ are bounded by $e^{CL}$. At any fixed higher order, the chain rule gives the same recursion plus terms $O(\delta_i)$ involving only bounded lower derivatives. Thus every prefix inverse and its derivatives through order $r+1$ are uniformly bounded on the transported compact sets. The reference densities are uniformly $C^r$ by the ordinary change of variables, with supports in one compact by linear growth. Only those reference densities require smoothness. Telescope the composition using TV contraction of each **student** Markov kernel on differences of input measures. It suffices to prove a one-step bound for a clean input density $p$ with these uniform properties.

**Translation branches.** Suppress the step subscript, use $\eta$ for step length and $h$ for that step's state spacing. Write $q$ for a lattice state code and $\pi_q(z)=\prod_j K_r((z_j-q_j)/h)$. Conditional on $q$ and the hidden noise outcome the student is a translation. With $T(x)=x+\eta f(x)$ and $E_q(x)=V(q)-f(x)$, its density satisfies the exact identity
$$
s(T(x))=\sum_q E\left[(p\pi_q)(x-\eta E_q(x))\right].\tag{2}
$$
This formula includes folds. Although the hidden law depends on $q$, it does not depend on $x$ once $q$ is fixed. Any term contributing to (2) has $|q-x|\le C h$. Indeed its source $z$ is in the support of $p$ and within $C h$ of $q$, the velocity differs from $f(z)$ by $O(h)$, and $T^{-1}$ is uniformly Lipschitz. Terms contributing to the Taylor polynomial at $x$ satisfy this bound as well. Hence only a bounded number of codes need be considered, and $|E_q(x)|\le C h$ for all of them.

**Knot planes.** Expand (2) to order $r-1$ with $E_q(x)$ fixed. Away from the spline knots, derivatives of order $k\le r$ of $p\pi_q$ are bounded by $C h^{-k}$ for $h\le1$. If $x$ is farther than $C\eta h$ from every knot hyperplane, the Taylor remainder is $O(\eta^r)$. Inside these strips the function has $r-2$ continuous derivatives with the last one Lipschitz at scale $C h^{-(r-1)}$. Therefore the remainder, including the a.e. Taylor term of order $r-1$, is bounded by $C\eta^{r-1}$. On the compact the union of strips has volume $O(\eta)$ uniformly in $h$ and translation because the knot spacing is $h$. This proves an integrated $O(\eta^r)$ remainder, including for the tent kernel with kinks. Using multi-index notation,
$$
s(T(x))=\sum_{|\gamma|<r}
\frac{(-\eta)^{|\gamma|}}{\gamma!}
\left.\partial_z^\gamma\left[p(z)\sum_q\pi_q(z)E(E_q(x)^\gamma)\right]\right|_{z=x}
+O_{L^1}(\eta^r).\tag{3}
$$

**Differentiated interpolation.** For $j=|\gamma|\ge1$, the smooth function
$$
H_x(u,e)=(F(x+u,e)-f(x))^\gamma
$$
vanishes to order $j$ at zero. Taylor-expand it there through degree $r-1$ with remainder $O(h^r)$ for relevant $u=q-x$ and hidden errors $e=O(h)$. In (3) the differentiated remainder costs at most $C h^{r-j}$ because derivatives hit $p\pi_q$, not the hidden law or the remainder at the fixed code. To see the polynomial terms, draw the input code according to $\pi_q(z)$ and write $q-x=(z-x)+e_0$. The joint moments of $(e_0,e)$ through degree $r-1$ are constants in $z$ by the scalar argument above. Each polynomial term containing one error factor has zero expectation. Each term containing two or more gives a polynomial in $z-x$ with coefficients $O(h^2)$ even after differentiating at $x$. The terms with no error are just the Taylor polynomial of $(f(z)-f(x))^\gamma$. Thus for $1\le j<r$ the difference between the derivative in (3) and
$$
\left.\partial_z^\gamma[p(z)(f(z)-f(x))^\gamma]\right|_{z=x}
$$
is $O(h^2+h^{r-j})$. The zeroth term is exactly $p(x)$. This calculation does not differentiate the internal random quantizers.

**Identification of the teacher series.** For fixed $x$, push $p(z)$ by $z\mapsto z+\eta(f(z)-f(x))$. Its density at $x$ is exactly $p(x)/\det(I+\eta Df(x))$. For each $j<r$, differentiating the pushforward against a smooth compact test function $j$ times at $\eta=0$ and integrating by parts gives its pointwise Taylor coefficient
$$
(-1)^j\sum_{|\gamma|=j}\frac1{\gamma!}
\left.\partial_z^\gamma[p(z)(f(z)-f(x))^\gamma]\right|_{z=x}.
$$
The identities are pointwise because both the inverse density and the distributional derivatives at zero are continuous. At $x$ the remainder in the determinant series is uniformly $O(\eta^r)$ on the compact.

Subtract the teacher density at $T(x)$ from (3) and use the bounded Jacobian to return to the output coordinate. The TV error is at most
$$
C\left[\eta^r+\sum_{j=1}^{r-1}\eta^j(h^2+h^{r-j})\right].
$$
When $r=2$ this is $O(\eta h+\eta^2)$. When $r\ge3$, all summands are $O(\eta h^2)$ except possibly the last term $\eta^{r-1}h$. It is bounded by $(\eta h^2+\eta^{2r-3})/2\le(\eta h^2+\eta^r)/2$. This gives the claim after summing steps. For a general integrable initial density, approximation by smooth compact densities and TV contraction still imply convergence as $h,\delta\to0$, without this uniform rate.

