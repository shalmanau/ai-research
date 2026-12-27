# The branch-weight assumption cannot be discarded for Wasserstein budgets

A counterexample uses the standard Gaussian density $p$ on $\mathbb R^2$. Put $z=(x,y)$ and define the analytic vector field
$$
F(x,y)=e^{-(x^2+y^2)/2}\,(-2xy,2x^2-1).
$$
All its derivatives are bounded. Direct differentiation gives
$$
\operatorname{div}F=-y e^{-(x^2+y^2)/2},\qquad \operatorname{div}(pF)=0.
$$
Let $T_t$ be its time-$t$ flow. It exists globally, is an analytic diffeomorphism and preserves the Gaussian law. The last statement follows by differentiating $p(T_tz)\det DT_t(z)$ in $t$, obtaining zero. Both $T_t$ and its inverse are Lipschitz for each fixed $t$ by the bounded first derivative of the field.

Take $T=T_t$ for a sufficiently small fixed positive $t$ and $u(z)=\det DT_{-t}(z)$. The function $u$ is bounded above and below by positive constants by the divergence integral formula. Its derivative in $t$ at zero equals $y e^{-\|z\|^2/2}$. The values at $(0,1)$ and $(0,-1)$ therefore differ for small positive $t$. It is a nonconstant real-analytic function, so some partial derivative is analytic and not identically zero. The zero set of that partial derivative has Lebesgue measure zero. In particular $\nabla u$ is nonzero almost everywhere, as required in per-teacher.md.

Let every branch be the identity for every seed count. The branch Jacobian is one. The teacher and student laws are identical. All ordinary and volume-pushforward Wasserstein distances and TV are exactly zero. Dropping the weight condition would incorrectly predict a positive leading lower bound at zero Wasserstein budget. In fact Gaussian preservation gives $p(T^{-1}z)/p(z)=1/u(z)$, so $\epsilon_B=\mathbb E\min(1,|1-1/u(X)|)>0$ independently of $B$. Same-input ordinary movement is also nonzero and does not satisfy the critical scaling. This example invalidates only an extension without the matching hypothesis.

The analytic zero-set fact is standard. A proof via the implicit function theorem appears in [Mityagin, The Zero Set of a Real Analytic Function](https://arxiv.org/abs/1512.07276). For this flow one may instead use Taylor expansion of a nonzero partial derivative and the local submersion theorem on its first nonvanishing derivative to cover its zero set by countably many null hypersurface patches.
