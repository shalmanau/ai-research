# A direct finite certificate for smooth convex losses

This is a finite-sample counterpart to the [KL frontier](kl-envelope.md). It follows from a lattice support line with asymmetric penalties. It avoids numerical integration over a family of testing hinges. All probability statements concern the ideal continuous latent model of T1.

Let $q$ and $s$ be teacher and student densities as in critical-envelope.md. At each output $y$, choose a common positive anchor $r$, put $z=q/r$, and write the incoming preimage weights $w_j$, so $s=\sum_jw_j$ almost everywhere. These weights already include the seed probabilities. Let $f$ be convex with $f(1)=0$, supporting slope zero at 1 and finite on $(0,\infty)$. For an arbitrary real slope $\alpha$ consider
$$
h(v)=z f(v/z)-\alpha v.
$$
Assume a minimum on $[0,\infty)$ occurs at some $v_*\in[k,k+1]$ for an integer $k\ge0$. Require finite supporting slopes $-\gamma\le0$ at $k$ and $\delta\ge0$ at $k+1$. The numerical choices may depend measurably on $y$, but must be shared across all preimages of this output. Set
$$
m=\min(h(k),h(k+1)),\quad
d(v)=\min(\gamma\{v\},\,\delta(1-\{v\})).
$$
The tangent inequalities at the two integers give $h(v)\ge m-d(v)$ for $k\le v\le k+1$. Elsewhere $h(v)\ge m$ by monotonicity on either side of the minimizer. Also
$$
d(v)=\min_{n\in\mathbb Z}\{\gamma(v-n)_++\delta(n-v)_+\}
$$
is subadditive and continuous. Thus
$$
q f(s/q)\ge \alpha s+r m-\sum_j r\,d(w_j/r).
$$
The area formula and integration give the certificate
$$
\boxed{D_f(s\Vert q)\ \ge\
\mathbb E_{X,I}\left[\alpha(S_I X)-
\frac{d_{S_I X}(w_I(X)/r(S_I X))}{w_I(X)/r(S_I X)}\right]
+\mathbb E_{Y\sim q}\left[\frac{m(Y)}{z(Y)}\right].} \tag{1}
$$
Any coupling of the two evaluations works. The student term uses a single sampled branch and no student inverse. The measured $z(y)$ must correspond to the **true teacher density** when calculating $m,\gamma,\delta$. When an exact slope or positive anchor is unavailable on part of the output space, use the trivial inequality $q f(s/q)\ge0$ there by setting both evaluated contributions to zero on that region.

In particular $d(v)/v\le\gamma$ and $d(v)/v\le\max(\gamma,\delta)\min(1,|1-1/v|)$. Restricting coefficients to a compact admissible range, or scaling the loss, gives a bounded witness. A robust construction chooses $k=\lfloor z\rfloor\ge1$ and the secant
$$
\alpha=z[f((k+1)/z)-f(k/z)],\quad
\gamma=\alpha-f'(k/z),\quad\delta=f'((k+1)/z)-\alpha.
$$
This makes the two values defining $m$ equal, with supporting slopes of the required signs. For non-differentiable $f$ use the appropriate supporting slopes. With $f(t)=t\log t-t+1$ or $f(t)=t-1-\log t$ and $z\ge1$, the endpoint ratios lie in $[1/2,2]$. Thus $|\alpha|\le1$, $\gamma,\delta\le2$, and the two sampled terms are bounded. The case $z<1$ cannot use the same secant with reverse KL since $f(0)=\infty$.

## An explicit bounded extension for small z in the two KL directions

When $0<z<1$, the obstruction to using the first interval is the infinite derivative at zero. There are direct alternatives. These affect the finite certificate only.

For forward KL take the secant between zero and one as above. It is finite but no finite tangent at zero gives exact equality across the interval because $-v\log v$ grows faster than $v$ there. Instead fix $0<\eta<1$, use the supporting slope $\alpha=f'(\eta/z)$ so $v_*=\eta$, and set $m'=\min(h(1),h(a)-a h'(a))$ for any $0<a<\eta$. The tangent at $a$ is valid all the way to zero and has intercept $h(a)-a h'(a)$. Take $\gamma=-h'(a)$, $\delta=h'(1)$ and replace $m$ by $m'$ throughout. This gives a valid bounded expression on $z\ge z_{\min}>0$. Discard smaller $z$ if necessary.

For reverse KL an exact first-interval support is possible at $\alpha=0$. Now $h(v)=v-z-z\log(v/z)$, $m=h(1)$, $\delta=1-z$. The maximum of $(m-h(v))/v=(1-v+z\log v)/v$ on $(0,1]$ is $\gamma=z\exp(1/z-1)-1$, attained at $v=\exp(1-1/z)$. Then $h(v)\ge m-\gamma v$ and the tangent at 1 yields $h(v)\ge m-\delta(1-v)$. This establishes the same inequality. Use a strictly positive lower bound on $z$ for bounded numerical evaluation. At zero student density the reverse KL integrand is infinite, so the inequality still holds.

## Relation to the TV case

For $f(t)=(t-\lambda)_+$, choose $\alpha\in[0,1]$ at the minimizer $v_*=\lambda z$. Endpoint slopes can be taken as $-\alpha$ and $1-\alpha$. One obtains the same asymmetric periodic tent as in T1. This last algebraic identity also holds for testing hinges without the normalization $f(1)=0$ when used directly on the entire output space.
