# Finite banks of scalar dithers

This note isolates an implementable special case of the [residual lattice](residual-lattice.md) theorem. For one output residual, the **same seed count and asymptotic mean squared error** can give different powers of total variation according to how the shifts are chosen. No statement about independently dithered hidden layers or finite-precision reporting follows automatically.

## Model

Let $X$ be standard normal, $T$ an increasing diffeomorphism of the line, $R=T^{-1}$ and $u=R'$. Assume $0<m\le u\le M$, $u$ globally Lipschitz and smooth with nonzero derivative on an open set of full measure. Let $Y=T(X)$, $q=p(R)u$, $C=\int p(R)$ and $C_2=\int p(R)/u$. Use a step $\Delta>0$ with $B^2\Delta\to\kappa>0$. For fixed offsets $d_1,\ldots,d_B\in[0,1)$, the student picks a uniform index $I$ for each draw and returns
$$
S_I(x)=x+\Delta\left[\left\lfloor\frac{T(x)-x}{\Delta}-d_I+\frac12\right\rfloor+d_I\right].
$$
The output density $s_{\mathcal D}$ conditions on the entire offset bank $\mathcal D$. There is no clipping. A bounded $T-\mathrm{id}$ suffices for finitely many output corrections in each branch. The equispaced bank has $d_i=(i-1)/B$. A random bank consists of $B$ independent uniform offsets sampled **once**, then reused. The bank-averaged law $\mathbb E_{\mathcal D}s_{\mathcal D}$ also describes fresh continuous offsets at every draw. Averaging the law before taking a divergence changes the question.

## Rates

For both banks, with expectation over the random bank when applicable,
$$
\mathbb E|S_I X-TX|^2=\Delta^2(1/12+o(1)).
$$
The random-bank equality is exact at every $B$ when averaged over banks. The equispaced bank has
$$
B\,\mathrm{TV}(s_{\mathcal D},q)\to C/6,\qquad
B^2 D_{\rm KL}(s_{\mathcal D}\Vert q),\quad B^2 D_{\rm KL}(q\Vert s_{\mathcal D})\ \to C_2/12.
$$
This is (3)–(5) of residual-lattice.md with no perturbation. For the random bank let $v(y)=\{u(y)\}(1-\{u(y)\})$. Then
$$
\boxed{\sqrt B\,\mathbb E_{\mathcal D}\mathrm{TV}(s_{\mathcal D},q)
\to \frac1{\sqrt{2\pi}}\int p(R(y))\sqrt{v(y)}\,dy.}
$$
If $u\ge1$ throughout, both KL directions satisfy
$$
\boxed{B\,\mathbb E_{\mathcal D}D_{\rm KL}
\to \frac12\int p(R(y))\,v(y)/u(y)\,dy.}
$$
If $u(y_0)<1$ at even one point, then for every sufficiently large finite $B$ there is positive probability that $D_{\rm KL}(q\Vert s_{\mathcal D})=\infty$. The probability can be extremely small, but the expectation is infinite. These rates are expectations over fixed reused banks. They do not assert concentration about those expectations. If $q''$ is integrable, the bank-averaged law instead has TV at most $\Delta^2\|q''\|_1/48$ by the centered uniform convolution and Taylor's formula with integral remainder.

## Proof

At a fixed output $y$, each branch contributes all points of a translated grid of mesh $\Delta$ in $[R(y-\Delta/2),R(y+\Delta/2))$. Put
$$
\rho(y)=\frac{R(y+\Delta/2)-R(y-\Delta/2)}{\Delta},\qquad f=\{\rho(y)\}.
$$
Each uniform offset gives an independent count $\lfloor\rho\rfloor+\mathrm{Bernoulli}(f)$. Therefore the random-bank total count $N$ has law $B\lfloor\rho\rfloor+\mathrm{Binomial}(B,f)$ at each location. This one-point formula requires no spatial independence. Also $|\rho-u|\le \mathrm{Lip}(u)\Delta/4$. The Gaussian ratio estimate for the actual incoming weights in residual-lattice.md holds for any choice of offsets. Replacing $s_{\mathcal D}$ by $N p(R)/B$ costs $O(\Delta)$ in integrated absolute error uniformly over banks. Thus the leading scaled TV term is the integral of $p(R)/2$ times $\mathbb E|N-B\rho|/\sqrt B$. At each noninteger $u(y)$ the triangular-array binomial central limit theorem and uniform integrability give convergence to $\sqrt{2v(y)/\pi}$. At an integer the expression tends to zero by the variance bound. The same variance bound gives a constant integrable majorant after multiplication by $p(R)$.

When $u\ge1$, $\rho\ge1$ and $N\ge B$. Hence $N/(Bu)$ is uniformly bounded above and away from zero. The Gaussian weight error changes either KL by $O(\Delta)$ after integration, using the exponential ratio estimate and finite Gaussian moments. Taylor expansion on the resulting compact ratio interval gives the leading half squared relative mismatch. Its expectation at each $y$ is
$$
\frac12\left[\frac{f(1-f)}{Bu^2}+\frac{(\rho-u)^2}{u^2}\right].
$$
The integrated third-order remainder is $O(B^{-3/2}+\Delta^3)$ by the binomial fourth moment bound and Hölder's inequality. Multiplying by $B$ and integrating against $q$ yields the result. If instead $u(y_0)<1$, for small enough $\Delta$ the count there is zero with probability $(1-\rho(y_0))^B>0$. Almost surely no boundary tie occurs at that fixed point. On this event a whole neighborhood lacks preimages, so the positive teacher density loses absolute continuity with respect to the student.

## Why equispacing is natural

For any deterministic bank subjected to one uniformly random common rotation modulo one, the count at each $y$ is integer-valued with mean $B\rho(y)$. Among integer laws at a given mean, every convex cost is minimized by support on the two bracketing integers, by linear interpolation of its integer values. Equispacing attains this simultaneously at every $y$, at every rotation. This is an exact count statement. Individual incoming Gaussian weights still vary, which is why the density comparison above uses explicit error estimates.

For any fixed finite shift list and any interval of length $\rho$ in grid units, support coverage is guaranteed if the maximum circular gap between shifts is at most $\rho$. The equispaced gap is $1/B$, its smallest possible value for $B$ points. Independent random shifts need not satisfy this worst-case coverage condition.
