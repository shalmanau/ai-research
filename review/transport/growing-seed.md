# A change of leading constant as the number of bits grows

An extension developed during the review. This is a mathematical claim for internal checking. Literature priority is unresolved. The upper construction permits arbitrarily many pieces and is not an efficient neural architecture.

## Setting and claims

Use the notation of T1. A teacher $T$ pushes a positive density $p$ to $q$. Write $R=T^{-1}$ and $J=|\det DT|$. A student $S_I$ uses a uniform independent seed $I\in\{1,\ldots,B\}$, with branch Jacobians $D_I>0$ and the piecewise Lipschitz assumptions of T1. Its density is $s_B$. Let $D(x)>0$ be a candidate limiting Jacobian. Put
$$
u(y)=D(Ry)/J(Ry),\qquad U=u(TX),\qquad
r_B(y)=p(Ry)/(B D(Ry)),\qquad w_I(X)=p(X)/(B D_I(X)).
$$
Define the weight error and the movement measured in inverse volume
$$
\epsilon_B=\mathbb E\min\left(1,\left|1-\frac{r_B(S_I X)}{w_I(X)}\right|\right),\qquad
h_B=\mathbb E|u(S_I X)-u(TX)|.
$$
Assume $U$ has a density and $C=\mathbb E[1/U]<\infty$. Let $B\to\infty$ with $B\epsilon_B\to0$.

1. For any movement, $\liminf B\,\mathrm{TV}(s_B,q)\ge C/8$.
2. If $B^2 h_B\to0$, then $\liminf B\,\mathrm{TV}(s_B,q)\ge C/6$.
3. Both constants are sharp, even on one common one-dimensional example with a Gaussian source, a $C^{1,1}$ bi-Lipschitz teacher, $D=1$ and finitely many translation pieces for each seed. The constant $C/8$ is achieved with $\mathbb E|S_I X-TX|=O(B^{-2})$ and $u$ Lipschitz. Thus replacing little-oh by big-oh in assertion 2 is false. Both constructions work along powers of two.

The rates are statements about a growing sequence of independent uniform seed cardinalities. They do not invalidate the T1 fixed-seed result or its iterated limit.

## Lower bounds

For $v>0$ and $a\in[0,1]$ set $d_a(v)=\min(a\{v\},(1-a)(1-\{v\}))/v$, with braces denoting the fractional part. The T1 normalized support is $a-d_a(v/r)$. For every $v>0$,
$$
0\le d_a(v)\le\mathrm{dist}(v,\mathbb Z)/v\le\min(1,|1-1/v|).
$$
Apply T1 at $\lambda=1$ to the same-input coupling with the anchor $r_B$ and any measurable coefficient $a(y)$. The preceding bound yields
$$
\mathrm{TV}(s_B,q)\ge
\mathbb E d_{a(TX)}(BU) - \mathbb E |a(S_I X)-a(TX)|-\epsilon_B. \tag{1}
$$
With $a=1/2$ everywhere, the first term becomes $\mathbb E[\mathrm{dist}(BU,\mathbb Z)/(2BU)]$ and the middle penalty vanishes. The mean of distance to the nearest integer over a period is $1/4$. For any bounded Riemann-integrable periodic $f$, $\mathbb E[f(BU)/U]\to C\int_0^1 f$ for period one by approximating the integrable density $p_U(u)/u$ with compact step functions. This proves assertion 1. Equivalently, the Lipschitz distance to the lattice $r_B(y)\mathbb Z$ directly gives $2\,\mathrm{TV}\ge \mathbb E[\mathrm{dist}(BU,\mathbb Z)/(BU)]-\epsilon_B$ after applying the triangle inequality to all student preimage weights.

For $0<\delta<1/2$, smooth the sawtooth $1-\{v\}$ by straight lines over $[j-\delta,j+\delta]$ about every positive integer $j$. Denote the resulting continuous function by $b_\delta(v)$. It is $1/(2\delta)$-Lipschitz. Outside these intervals the coefficient maximizes $d_a(v)$, with value $\{v\}(1-\{v\})/v$. Inside, the loss from smoothing is at most $\delta/v$. Choose $a(y)=b_\delta(Bu(y))$ in (1). Then
$$
B\,\mathrm{TV}(s_B,q)\ge
\mathbb E\frac{\{BU\}(1-\{BU\})}{U}
-\delta C-\frac{B^2h_B}{2\delta}-B\epsilon_B.
$$
First take the lower limit in $B$, then $\delta\downarrow0$. The period mean is $1/6$, proving assertion 2. At finite $B$, optimizing the smoothing upper penalty gives $\sqrt{2CB^2h_B}$ when the minimizer lies below $1/2$.

## Construction at the boundary

On the entire real line let $p$ be the standard Gaussian density, $D=1$, and choose
$$
u(y)=1+\mathrm{dist}(y,\mathbb Z),\qquad
R(y)=\int_0^y u(t)\,dt,\qquad T=R^{-1}.
$$
Then $T$ is a $C^{1,1}$ diffeomorphism and $q(y)=p(R(y))u(y)$. The variable $U$ has a density because $u$ is piecewise affine with slopes $\pm1$ on countably many intervals and $T(X)$ has a density. Here $C=\int_{\mathbb R}p(R(y))\,dy$.

Take any even $B$. Round $u$ to $u_B=\mathrm{round}(Bu)/B$. Put $R_B(y)=\int_0^y u_B(t)\,dt$, $T_B=R_B^{-1}$. On every monotone half-period the rounding error has zero integral on each subinterval where $Bu$ runs from one integer to the next. Its primitive has absolute value at most $1/(8B^2)$ within a subinterval by the area of a triangle. Thus
$$
\|R_B-R\|_\infty\le 1/(8B^2),\qquad
\|T_B-T\|_\infty\le 1/(8B^2).
$$
The second bound uses $u,u_B\ge1$. The density of $T_B(X)$ is $q_B(y)=p(R_B(y))u_B(y)$. Replacing $p(R_B)$ with $p(R)$ costs $O(B^{-2})$ in $L^1$ after multiplication by $u_B$, since substituting $z=R_B(y)$ bounds the difference by $\int\int_{z-\eta}^{z+\eta}|p'(t)|\,dt\,dz\le 2\eta\|p'\|_1$ with $\eta=1/(8B^2)$. Consequently
$$
2B\,\mathrm{TV}(q_B,q)=
\int p(R(y))\,\mathrm{dist}(Bu(y),\mathbb Z)\,dy+O(B^{-1})
\ \longrightarrow\ C/4.
$$

It remains to realize this intermediate law with the prescribed Jacobians. On $[-B,B]$ subdivide every interval of constancy of $u_B=m/B$ into output blocks $H$ of length $\ell\le B^{-3}$. Its input block $R_B(H)$ has length $m\ell/B$. Divide the output into $B$ slots of width $\ell/B$ and the input into $m$ slots of that width. In seed $i=0,\ldots,B-1$, translate input slot $j=0,\ldots,m-1$ onto output slot $(i+j)\bmod B$. Each output slot receives $m$ preimages across seeds. On the input complement of $R_B([-B,B])$ use identity. There are finitely many pieces and all derivatives equal one almost everywhere.

Replacing $p$ by its input block averages, leaving the tails unchanged, costs at most $(3/2)B^{-3}\|p'\|_1$ in $L^1$ by interval averaging. On this modified input the randomized translations and the deterministic $T_B$ have identical output densities contributed by the blocks. Contractivity of TV under a Markov kernel and the Gaussian tails show $\mathrm{TV}(s_B,q_B)=O(B^{-3})$. The tails have probability $o(B^{-k})$ for each fixed $k$ because $R_B(\pm B)=\pm5B/4$.

Within the blocks, $S_i(x)$ and $T_B(x)$ lie in the same interval of width at most $B^{-3}$. The tails also have negligible first moments. Hence the mean same-input displacement is at most $1/(8B^2)+O(B^{-3})$, and $h_B=O(B^{-2})$ by Lipschitz continuity. For the weight error, $|R(S_i x)-x|\le(3/2)(1/(8B^2)+B^{-3})$ on the blocks. Multiplying the ratio error by $p(x)$ cancels its denominator. The same integral bound with $|p'|$ as above gives $\epsilon_B=O(B^{-2})$, including the clipped unit contribution from the tails. This proves attainment of $C/8$ under the hypotheses.

For $C/6$, apply the T1 sharpness construction for each fixed $B$ with arbitrary small excess in TV and arbitrary small mean displacement, then take a diagonal sequence. The weight error goes to zero at each fixed $B$ by convergence in probability and boundedness. Choose each approximation so that the TV discrepancy from its fixed-$B$ target, $\epsilon_B$, and mean displacement are all below $B^{-3}$. The periodic average for the T1 target then gives $C/6$. This completes assertion 3.

## Limitations

The mean movement $h_B$ controls the particular Lipschitz coordinate $u$. If $u$ is steep or only measurable, an ordinary displacement bound alone may be inadequate. The condition $B\epsilon_B\to0$ restricts sequences with substantial variation in branch volume or the source density along the displacement. The construction imposes no index size or runtime limit on the generator. It demonstrates a sharp theoretical distinction without establishing its numerical relevance to any trained model.
