# Local multiplicity in compressed transports

Independent mathematical audit of the boost group's H8 equations (1), (2) and (6), and an extension to randomized generators. This is separate from the negative empirical H8a promotion decision. We derive the finite inequality via a lattice support line, with no use of mixed-integer cut theory. The setting is ideal real arithmetic with a continuous latent source. A finite set of pseudorandom machine coordinates is not absolutely continuous.

## Setup

Let $X$ have strictly positive continuous density $p$ on $\mathbb R^d$, $T$ a $C^1$ diffeomorphism and $Q=T_\#P$ with density $q$. Write $J=|\det DT|$. A student uses a seed $i$ drawn uniformly from $\{1,\ldots,B\}$, independently of $X$. Its branch $S_i$ is piecewise Lipschitz on a countable measurable partition, with absolute Jacobian $D_i(x)$ positive and finite a.e. Discard null exceptional inputs. The area formula gives the density
$$
s(y)=\sum_{i,x:S_i(x)=y} w_i(x),\qquad w_i(x)=\frac{p(x)}{B D_i(x)} .
$$
Coincident preimages in different branches are counted separately. No invertibility of a branch is required. The deterministic case is $B=1$. The sum may have infinitely many positive terms, but it is finite almost everywhere.

## A bounded certificate using a lattice support line

For $0\le a\le1$, $r>0$ define
$$
F_{a,r}(v)=\max_{j\in\mathbb Z_{\ge0}}\{a j r-(jr-v)_+\},\qquad
H_{a,r}(v)=F_{a,r}(v)/v \quad (v>0).
$$
Use $H(0)=0$. An optimizer is one of the two integers bracketing $v/r$. Thus $0\le H\le a$ and $H_{a,r}(v)=F_{a,1}(v/r)/(v/r)$. If $\theta=\mathrm{frac}(v/r)$ then
$$
F_{a,r}(v)=a v-r\min(a\theta,(1-a)(1-\theta)).
$$
This reproduces the function in (1). Choose arbitrary measurable $a,r$ depending on the output location. For $\lambda>0$, any nonnegative $v_j$ with finite sum $s$ satisfy, pointwise,
$$
(s-\lambda q)_+\ \ge\ \sum_j F_{a,r}(v_j)-F_{a,r}(\lambda q).
$$
Indeed, choose the maximizing integer for each of finitely many $v_j$ and call the sum of those integers $M$. The hinge is nondecreasing and 1-Lipschitz. It is at least $(Mr-\lambda q)_+$ minus the sum of the positive shortfalls $(m_jr-v_j)_+$. The former is at least $aMr-F_{a,r}(\lambda q)$ by definition. Pass to countably many terms by monotonicity.

Take $v_j$ to be the preimage weights. Write $I$ for the student seed, $Y\sim Q$, and allow any coupling between $(X,I)$ and $Y$ with these specified marginals. Integrating gives
$$
\int(s-\lambda q)_+
\ \ge\
E\left[H_{a(S_I X),r(S_I X)}(w_I(X))
-\lambda H_{a(Y),r(Y)}(\lambda q(Y))\right].
$$
The expectation on the right can use **one** branch sampled per input. The first term requires no student inverse. At $\lambda=1$ the left side equals total variation in the convention $\tfrac12\int |s-q|$. I find no issue with (1), including its use of a common approximate teacher inverse to choose the anchor functions. Such an inverse cannot replace the true $q(Y)$ in the second term without an error analysis.

## Same-input approximation and an exact role for discrete randomness

Fix the number of seeds $B$. Suppose a sequence $S_{i,n}$ satisfies $S_{I,n}(X)\to T(X)$ and $D_{I,n}(X)\to D(X)$ in probability. Let $D$ be finite, positive and continuous. Put
$$
U(x)=D(x)/J(x),\quad z(x)=B U(x),\quad k(x)=\lfloor z(x)\rfloor,\quad \theta(x)=z(x)-k(x).
$$
For each fixed $\lambda>0$,
$$
\liminf_n\int(s_n-\lambda q)_+
\ \ge\
E_P\left[(1-\theta)(k/z-\lambda)_+
+\theta((k+1)/z-\lambda)_+\right].
$$
**Proof.** Set $r(Tx)=p(x)/(B D(x))$, so $q(Tx)/r(Tx)=z(x)$. For any continuous $a$ the first normalized weight tends to one in probability. More precisely $w_{I,n}(X)/r(S_{I,n}X)\to1$. The corresponding $H$ tends to $a(TX)$. Hence the bound becomes the integral of
$$
a-\frac{F_{a,1}(\lambda z)}{z}
=\min_{j\ge0}\left\{(j/z-\lambda)_++a(1-j/z)\right\}.
$$
This is the best height at 1 of a line with slope $a$ lying below the hinge at every nonnegative lattice point $j/z$. The optimal height interpolates between the two adjacent knots around 1, giving the display. For the apparent jumps of the optimal slope at integer $z$, any measurable optimizer is enough. By Lusin's theorem approximate it by a continuous function agreeing off a set of arbitrarily small $Q$-probability, with values in $[0,1]$ using the Tietze extension theorem. The limiting integrand is bounded by $1+\lambda$ in absolute value. Apply the limit first for fixed approximation and send the exceptional mass to zero. The same compact extension of $\log r$ handles measurable positive finite $D$.

In particular define $\tau(v)=\mathrm{frac}(v)(1-\mathrm{frac}(v))/v$. The deterministic assertion (2) is correct, and the extension is
$$
\boxed{\liminf_n \mathrm{TV}(s_n,q)\ \ge\ E_P\,\tau(BU(X)).}
$$
This is a distributional obstruction even for arbitrarily small squared displacement. For fixed $B$ it vanishes only when $BU$ is integer-valued almost surely. Under continuity on a connected domain and strictly positive $p$ this means a constant. The conclusion applies to uniform seeds at fixed cardinality. Merely having a discrete output does not imply the prescribed local Jacobian limit. A student with activation-dependent scales or continuous bypasses must be analyzed separately.

## General convex losses

Let $f$ be lower-semicontinuous and convex on $[0,\infty)$, finite on $(0,\infty)$ and $f(1)=0$. Then
$$
\liminf_n D_f(s_n\Vert q)
\ \ge\
E_P\left[(1-\theta) f(k/z)+\theta f((k+1)/z)\right].
$$
Use $D_f=\int q f(s/q)$ with $0\cdot\infty=0$ on mixture terms. Subtract the supporting line with slope $f'_-(1)$ from $f$. The remainder is the integral against $f''(d\lambda)$ on $(0,\infty)$ of
$$
(t-\lambda)_+-(1-\lambda)_+-{\bf1}\{\lambda<1\}(t-1).
$$
For $\lambda<1$ this is $(\lambda-t)_+$ and otherwise $(t-\lambda)_+$. The functions are nonnegative, the atom at 1 is assigned to the latter, and the extension at zero follows by monotone convergence as $t\downarrow0$. Apply Tonelli and Fatou to the centered hinge losses. The linear part cancels both for densities and for the two-point interpolating distribution, since its mean is 1. This verifies equation (6). In particular $P\{BU<1\}>0$ implies infinite limiting reverse KL. That statement need not hold for a fixed discrete implementation or at a fixed positive measurement resolution. Attainment for each testing hinge does not by itself prove attainment for unbounded $f$.

## Sharpness and the cost of a finite seed

Fix any invertible $A$ and set $D=|\det A|$. Consider all finite-branch maps $S_{i,n}(x)=Ax+c_{i,n}(x)$ with each $c$ finite-valued and piecewise constant, common linear part $A$, and same-input convergence. The TV lower bound and every fixed testing hinge are sharp as **infima of limiting losses**. The number of pieces and the magnitude of the data structure are unconstrained.

Use a large compact cube partitioned into small macro cubes $C$. Replace the source and teacher densities on $C$ and $T(C)$ by their averages. Their $L^1$ errors vanish as the macro mesh decreases by uniform continuity and because $T(C)$ has diameter tending to zero. Within $A(C)$ and $T(C)$ take equal-sided fine cubes contained in their interiors. Denote the two counts $N$ and $M$. The volumes of skipped strips vanish by the null boundaries. Give the source **one copy per seed**. Map the $BN$ fine cubes by translations onto the $M$ slots cyclically. Each target slot receives one of the two neighboring integers bracketing $BN/M$, in proportions fixed by the mean. Every source cube in every seed has been used once. Pick a common ordering of input slots in each copy and concatenate the copies before allocating to targets. On unmatched strips or outside the large cube use the default map $Ax$.

For the averaged densities, each assigned slot contributes density $p_C/(BD)$ from each preimage. Thus the local density ratio is the integer multiplicity divided by $B D|C|/|T(C)|$. The allocation mean $BN/M$ tends to this denominator. Testing hinges are 1-Lipschitz in the student density and $\lambda$-Lipschitz in the reference, so strips and tails affect the integrals by vanishing amounts. Let the fine mesh decrease, then the macro mesh, then expand the original cube, taking a diagonal sequence. The local denominator tends to $B D/J(x)$ and the two-point expression is bounded by 1. The error for assigned points is at most the diameter of $T(C)$ regardless of seed. This also supplies convergence in probability. Finite second moments of $X,T(X)$ allow $L^2$ by choosing the omitted mass on each compact sufficiently small.

For a uniform seed with $b$ bits, $B=2^b$. Write $L_B$ for the sharp asymptotic TV floor above, taking the approximation limit for fixed $B$ first. The sequence on powers of two is nonincreasing because every design can duplicate seeds. It tends to zero by bounded convergence. Under the additional conditions that $U$ has a density and $E[1/U]<\infty$,
$$
\lim_{B\to\infty} B L_B=\frac16 E[1/U].
$$
Indeed $B L_B$ integrates the 1-periodic function $\{Bu\}(1-\{Bu\})$ against the integrable density $p_U(u)/u$. Approximate that density in $L^1$ by step functions on finite intervals, where the claim follows by summing complete periods. The period mean is $1/6$. This calculation concerns the **envelope of limiting errors**. It does not give a dimension-independent number of useful random bits for a particular network. A tail near $U=0$ can dominate.

Uniformity is substantive. At constant $U=4/3$, two equiprobable seeds leave $\tau(8/3)=1/12$. Two seeds with probabilities $1/3,2/3$ can instead cover one third of the target slots with multiplicities $(0,2)$ and the rest with $(2,1)$. Both branches average $4/3$ preimages per slot and the weighted multiplicity is constantly $4/3$. The fine-cube construction makes the limiting TV zero. A fixed number of unbiased binary digits cannot exactly generate those probabilities. Likewise a finite number of atoms at **each input**, with input-dependent probabilities and no uniform seed representation, need not satisfy the fixed-$B$ bound.

