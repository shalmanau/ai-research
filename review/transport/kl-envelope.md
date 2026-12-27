# The exact critical curve for both KL directions

This note extends [per-teacher.md](per-teacher.md) and [rms-envelope.md](rms-envelope.md). A smooth convex loss has a different rate, location weighting and phase offset from TV. A common construction works for forward and reverse KL, but requires explicit support coverage, even on tails with almost no mass.

## Setting and result

Use the per-teacher assumptions, with $p$ standard Gaussian, $R=T^{-1}$ globally bi-Lipschitz and $u=|\det DR|$ continuous, bounded above and bounded away from zero. Require $u$ to be $C^2$ on an open set of full measure with $r(y)=\|\nabla u(y)\|>0$ there. The finite uniform-seed student satisfies $B\epsilon_B\to0$ with $D=1$. The upper construction uses finitely many translations on measurable pieces for each seed. Its cardinality is unrestricted here.

Let $D_f(s\Vert q)=\int q f(s/q)$ with $f$ convex, lower semicontinuous on $[0,\infty)$ and finite on $(0,\infty)$, $C^2$ near 1 with $f(1)=f'(1)=0$ and $0<f''(1)<\infty$. For the upper bound assume also
$$
f(t)\le K(1+t)(1+|\log t|^k),\qquad 0<t<\infty,
$$
for some finite $K,k\ge0$. This includes both KL directions with $f(t)=t\log t-t+1$ and $f(t)=t-1-\log t$, where $f''(1)=1$. It does not generally cover Pearson chi-square. Define
$$
C_2=\int q(y)/u(y)^2\,dy,\qquad d\nu_2=q(y)dy/(C_2 u(y)^2).
$$
Take one of the four movement powers below. In each row the stated power can also be the corresponding Wasserstein distance raised to that power, using the ordinary or volume-pushforward laws. The same weight condition remains necessary for these versions.

| Movement power $d_B^p$ | $p$ | Weight $w(y)$ |
|---|---:|---|
| $\mathbb E\|S_I X-TX\|$ | 1 | $r/u$ |
| $\mathbb E|u(S_I X)-u(TX)|$ | 1 | $1/u$ |
| $\mathbb E\|S_I X-TX\|^2$ | 2 | $r^2$ |
| $\mathbb E|u(S_I X)-u(TX)|^2$ | 2 | $1$ |

For $\limsup B^{2p}d_B^p/C_2\le H$, the **sharp** lower bound is
$$
\boxed{\liminf\frac{B^2D_f(s_B\Vert q)}{C_2 f''(1)}\ \ge\
\sup_{\lambda\ge0}\left\{\int F_p(\lambda/w(y))\,d\nu_2(y)-\lambda H\right\}-\frac1{12}.} \tag{1}
$$
Here $F_1=F_*$ in critical-envelope.md and $F_2$ is given by (1) of rms-envelope.md. The zero movement and unconstrained leading constants are $1/12$ and $1/24$ respectively. For the last row the entire normalized curve is independent of the teacher. Below $H=1/720$ it equals $1/12-c^2/2+2c^3/3$, using the unique $c\in[0,1/2]$ satisfying $4c^5/15-4c^6/9=H$. At and above that budget it equals $1/24$.

## Local lower bound

Normalize $f''(1)=1$ by dividing $f$ by this constant. In [convex-certificate.md](convex-certificate.md) use the anchor $p(R(y))/B$ so $z=Bu(y)$. For any measurable coefficient $a(y)\in[0,1]$ set $A=a-1/2$, $\alpha=A/z$. As $z\to\infty$, the unique minimizer of $h(v)=z f(v/z)-\alpha v$ satisfies $v_*=z+A+o(1)$ uniformly in $A$. This follows from local strict convexity and $f'(1+t)=t+o(t)$. The adjacent integers bracketing the minimizer are within two of $z$ for all sufficiently large $z$. Their tangent penalties are $O(1/z)$ uniformly. If $m$ is the minimum over nonnegative integers then
$$
m+\alpha z=\frac1z\min_{n\in\mathbb Z}
  \left[\frac12(n-z)^2-A(n-z)\right]+o(1/z).
$$
Indeed, the convex objective has an integer optimum at one of the two neighboring integers of $v_*$. The quadratic optimum is within one of $z$ since $|A|\le1/2$. Uniform second-order approximation on this common bounded range proves the display. With $t=\{z\}$ the minimum equals
$$
\min\{\tfrac12 t^2+A t,\ \tfrac12(1-t)^2-A(1-t)\}
=g(a,t)-\tfrac12 t(1-t),\qquad
g(a,t)=\min(at,(1-a)(1-t)).
$$
The preimage correction in (1) of convex-certificate.md is at most $O(\epsilon_B/B)=o(B^{-2})$. Hence
$$
\frac{B^2D_f}{C_2}
\ge \int [g(a,\{Bu\})-\tfrac12\{Bu\}(1-\{Bu\})]\,d\nu_2
+\frac B{C_2}\int \frac{a-1/2}{u}\,(s_B-q)\,dy-o(1). \tag{2}
$$
The subtraction averages to $1/12$ as $u_\#\nu_2$ has a density. The error bound is uniform over bounded coefficients, including the $B$-dependent tests below.

## Movement terms

For ordinary mean length let $a=A_{\lambda u/r}(Bu)$ on compact regular regions, using the periodic functions of critical-envelope.md with smooth cutoff to $1/2$ outside as in per-teacher.md. The phase part of the spatial slope of $(a-1/2)/u$ is bounded by $B\lambda$. All other terms are bounded independently of $B$ on fixed regions, with zero variation outside the support. The Wasserstein bound, periodic averaging and an exhaustion then give the first row. For volume length, apply the same proof to scalar $z_0=u(y)$, choosing $A_{\lambda z_0}(Bz_0)$.

For squared ordinary length use the RMS proof with $\widetilde a=(a-1/2)/u$ and $a=A(y,Bu(y))$, where $A$ is smooth, periodic and $1/2$ off a compact regular region. The Taylor remainder after scaling is again $O(B^3d_B^2)=o(1)$, while the quadratic penalty in the limit is
$$
\frac1{4\lambda}\int \int_0^1 r(y)^2 |A_t(y,t)|^2\,dt\,d\nu_2(y).
$$
For squared volume movement, differentiate in the scalar $z_0=u(y)$ so $r$ in this display becomes 1. The RMS phase identity and its smooth approximation now give the two remaining lower bounds.

## Upper construction at the formal interpolation level

Take the perturbed inverse $\widetilde R=R\circ Z_B$ of per-teacher.md on fixed regular patches with phase primitives $\psi=P_c+d$. Let $\widetilde u=|\det D\widetilde R|$. As before, $B(\widetilde u-u)=\chi P'_c(\{Bu\})+O(B^{-1})$ on any patch. Also $p(\widetilde R)/p(R)=1+O(B^{-2})$ uniformly, since the nonzero perturbations have fixed compact support. Outside the supports both equalities hold with zero change.

Consider the interpolated objective
$$
I_B=\int q(y)\left[(1-\theta) f\!\left(\frac{j p(\widetilde R(y))}{Bq(y)}\right)
+\theta f\!\left(\frac{(j+1)p(\widetilde R(y))}{Bq(y)}\right)\right]dy,\qquad
j+\theta=B\widetilde u,\quad j\in\mathbb Z,\quad 0\le\theta<1.
$$
Both ratios are $1+O(B^{-1})$ uniformly. Taylor expansion gives, with the normalization $f''(1)=1$,
$$
B^2 I_B/C_2=\int \tfrac12[(1-\theta)(j-Bu)^2+\theta(j+1-Bu)^2]\,d\nu_2+o(1).
$$
The interpolation is uniformly Lipschitz in $B\widetilde u$ on bounded distances to $Bu$. Replacing $B\widetilde u$ with $Bu+\chi P'_c(\{Bu\})$ costs $o(1)$. Now the two integer knots are adjacent to $Bu$ and the upper probability is $(1-\chi)t+\chi\mu_c(t)$, $t=\{Bu\}$. At an integer knot the zero-probability neighbor is immaterial. The interpolated squared loss is the TV interpolation less $t(1-t)/2$, by direct expansion. The scaled objective limit is therefore the same patch average of $V(c)$ as before, weighted by $\nu_2$ instead of $\nu$, less $1/12$.

The scaled movement on a full patch is $M_p(c,d)/w$ integrated against $\nu_2$, with $M_p=\int|\psi|^p$. Indeed the first-order physical shift magnitude is $|\psi|/(B^2ur)$ and the volume shift is $|\psi|/(B^2u)$. The ratios shown in the table follow after multiplying by $q$ and normalizing. Use the same profile selections as in per-teacher.md and rms-envelope.md with $\nu_2,w$ substituted. All one-sided derivative and dominated convergence arguments apply because they use only that the weight is positive and finite almost everywhere. The next step is necessary to ensure that the interpolated objective can actually be attained in both KL directions.

## No holes, including in the tails

For a fixed sufficiently large $B$, fix the perturbed map and work first on the output cube $K_L=[-L,L]^d$. The positive lower bound on $u$ and the uniform perturbation imply $(B-1)\widetilde u$ is bounded well above one. Subdivide $K_L$ into small dyadic blocks $A$ as in the realization lemma of per-teacher.md. Tile each output block **completely** by $M_A$ equal fine cubes. In the corresponding input set $\widetilde R(A)$ use all fine cubes of the same size contained in its interior, of count $N_A$. The ratio $N_A/M_A$ tends to the block average of $\widetilde u$ as the fine mesh tends to zero. At fixed $L$ and fixed block partition take the fine mesh sufficiently small on every block to ensure $(B-1)N_A/M_A\ge1$ and a uniform upper bound on the same ratio. The unmatched input strips have vanishing measure.

As in per-teacher.md, concatenate the $B$ copies of the input slots in seed order and translate cyclically onto the output slots. On unused input and outside the input domain use identity. **Additionally**, for the last seed only, override all assignments at $x\notin K_L$ by the identity. Thus every point outside $K_L$ receives at least density $p(y)/B$, and at most $p(y)$ since assigned cubes all land inside. On every output slot of $K_L$ at least one of the first $B-1$ seeds has an assigned preimage by the count condition, independent of the last-seed override.

In fact for all sufficiently large $B$ and all sufficiently fine decompositions, the assigned mass inside $K_L$ is bounded below by $c\,q(y)$ and above by $C'\,q(y)$ for constants independent of $L$. The reason is that the number of assigned preimages is between $\lfloor(B-1)N_A/M_A\rfloor$ and $\lceil B N_A/M_A\rceil$, both of order $B$ by the fixed lower and upper bounds on $\widetilde u$. Also $p(\widetilde R(y))/q(y)$ is bounded above and below by positive constants. At fixed $L$ one can refine the block partition so that $p$ on each $\widetilde R(A)$ stays within a factor two of $p(\widetilde R(y))$ throughout, by positivity and compactness. Unassigned identity contributions add at most $p(y)$. Thus on the full real space
$$
s(y)\le C' q(y)+p(y),\qquad
s(y)\ge c\,q(y)\ \text{on }K_L,\qquad
s(y)\ge p(y)/B\ \text{on }K_L^c .
$$
With the growth assumption on $f$, the integrand $q f(s/q)$ is dominated by
$$
C_B(p(y)+q(y))(1+\|y\|^{2k})
$$
for the fixed $B$, since $\log(p/q)$ grows at most quadratically by bi-Lipschitz continuity and bounded positive $u$. This is integrable. The bound also controls tail effects when assignments overlap default images.

To see convergence to $I_B$, first choose an arbitrary fixed central output cube $K_D$ and take $L$ large enough that $K_D$ lies strictly inside both $K_L$ and $\widetilde R(K_L)$, and $\widetilde R(K_D)$ lies strictly inside $K_L$. These inclusions hold also for a small neighborhood of $K_D$. Then the last-seed override cannot affect assigned slots there. Default images in this central cube can come only from the vanishing input strips. For any fixed $L$ the strips cost a vanishing integral by the preceding bounds. Freezing $q$ and $p$ on sufficiently fine central blocks costs arbitrarily little by continuity of $f$ on compact positive ratio intervals. After freezing, the exact neighboring multiplicities give the interpolated cost with the block-averaged Jacobian. Passing to fine and then dyadic limits yields $I_B$ on the central cube by the same averaging argument as in per-teacher.md. One may choose $K_D$ along the dyadic grid or drop the boundary blocks, whose contribution vanishes. Finally let $D$ grow. The common integrable bound controls all exterior errors and the interpolated tail. This is a fixed-$B$ approximation argument, with no claimed uniform support tolerance in $B$.

Same-input movements converge at fixed $B$ to those of $\widetilde T$ since assignments stay within their target blocks and the identity deviations on the strips and outside inputs have integrable first and second moments. The last-seed override is also restricted to a vanishing Gaussian tail. The clipped branch-weight error converges with branch Jacobian one by boundedness and continuity as before. Choose all errors below $B^{-6}$ before the shape and patch diagonal limits. This proves attainment of (1). The same sequence can be chosen for both KL directions by enforcing their two fixed-$B$ tolerances simultaneously.

## Why these qualifications matter

Without complete coverage, an arbitrarily small set of omitted target slots of positive teacher mass makes reverse KL infinite. Small TV error alone cannot justify the smooth-loss approximation. Likewise Gaussian tail control of log ratios need not control a loss growing as an inverse power of a small ratio. The support construction here uses unrestricted finite pieces. The smaller cardinality construction for RMS–TV has unmatched strips, so it cannot be substituted in this proof without further work.
