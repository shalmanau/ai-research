# Sharpness for each regular teacher and ordinary length budgets

An extension of [critical-envelope.md](critical-envelope.md). This removes the need to choose a specially constructed teacher if the admissible students have unrestricted finite translation partitions. It also distinguishes a constraint on volume change from a constraint on ordinary Euclidean movement. All claims here concern ideal continuous laws.

## Assumptions

Let $p>0$ be a $C^1$ density on $\mathbb R^d$, $T$ a $C^1$ diffeomorphism and $R=T^{-1}$. Assume $X\sim p$ and $Y=T(X)$ have finite first moments. Write
$$
u(y)=|\det DR(y)|,\quad q(y)=p(R(y))u(y),\quad C=\int p(R(y))\,dy,\qquad
d\nu(y)=p(R(y))\,dy/C .
$$
Assume $0<m\le u\le M<\infty$ and that on an open set $\Omega$ of full Lebesgue measure the function $u$ is $C^2$ and $r(y)=\|\nabla u(y)\|>0$. In particular $u_\#\nu$ has a density, since in each neighborhood of a regular point $u$ can serve as one coordinate of a $C^1$ coordinate chart, and a countable subcover suffices. Here $u_\#$ denotes pushforward by $u$.

Use the same uniform $B$-seed student class and weight condition $B\epsilon_B\to0$ as in critical-envelope.md with $D=1$. The constructions use only $S_i(x)=x+c_i(x)$ for finite-valued piecewise constant $c_i$. No uniform bound on the number of pieces is imposed.

## Theorem

With the budget $\limsup B^2 h_B/C\le H$, the least possible limiting value of $B\,\mathrm{TV}(s_B,q)/C$ is exactly the function $\Phi(H)$ in (1) of critical-envelope.md for **each** teacher satisfying the above assumptions. The result holds for either
$$
h_B=\mathbb E|u(S_I X)-u(TX)|\quad\text{or}\quad
h_B=W_1(u_\#s_B,u_\#q).
$$
For the ordinary length budget $\limsup B^2\ell_B/C\le H$, the exact answer for each such teacher is instead
$$
\boxed{\Psi(H)=\sup_{\lambda\ge0}\left\{
\int F_*(\lambda/r(y))\,d\nu(y)-\lambda H\right\}},\qquad
F_*(L)=
\begin{cases}
1/8+L/32,&L\le1,\\
1/6-1/(24(1+L)^2),&L\ge1,
\end{cases} \tag{1}
$$
where either $\ell_B=\mathbb E\|S_I X-TX\|$ or $\ell_B=W_1(s_B,q)$. For a constant gradient magnitude $r_0$, $\Psi(H)=\Phi(r_0 H)$. For varying gradients, the formula allocates movement to locations where a given displacement is more effective. In both assertions the lower bound is a bound on the liminf for every admissible sequence. A sequence with an actual limit attains it.

The weight assumption involves the branch and its own latent input even in the Wasserstein versions. This is not a statement that two arbitrary close distributions must obey (1). In the same-input ordinary-length version the weight assumption is automatic, for example, for standard Gaussian $p$, translation branches and globally Lipschitz $R$. The clipped log-density estimate at the end of critical-envelope.md works unchanged with the Euclidean norm and a Gaussian tail cutoff $\sqrt{8\log B}$ in any fixed dimension.

## Lower bounds

Before the triangle inequality in (2) of critical-envelope.md, the coefficient term is exactly $\int a_B(s_B-q)$. If $a_B(y)=A_L(Bu(y))$, its absolute value is bounded by $BL W_1(u_\#s_B,u_\#q)$ using a coupling of the two one-dimensional laws. This proves both volume lower bounds by the earlier argument.

For ordinary length choose any $\lambda>0$ and smooth $0\le\chi\le1$ compactly supported in $\Omega$. Use
$$
a_B(y)=\tfrac12+\chi(y)\left(A_{\lambda/r(y)}(Bu(y))-\tfrac12\right),
$$
equal to $1/2$ off the support. The periodic $A_L$ is given in critical-envelope.md. The family has Lipschitz constant $L$ in the phase and at most $1/2$ in $L$, directly from the minima defining it. On the compact support, $r$ is bounded away from zero and $1/r$ has bounded derivative. The local Lipschitz bound in $y$ for the phase term is therefore $B(\lambda/r(y))\|\nabla u(y)\|=B\lambda$. Changes of $\chi$ and the parameter $\lambda/r$ contribute only $O_{\chi,\lambda}(1)$. More explicitly, compare nearby points first with $L$ frozen at the original point and then with the phase frozen at the second point. This bounds the local slope everywhere, including knots, and integrating on line segments gives the global bound $B\lambda+O_{\chi,\lambda}(1)$. Consequently the coefficient term is bounded by this constant times $W_1(s_B,q)$.

For any measurable subset $A$, $u_\#(\nu|_A)$ has an integrable density. Hence periodic averaging applies on each such subset. It also applies to profiles depending continuously and uniformly on a parameter in a compact range, by approximating the parameter with finitely many values on measurable subsets. The concavity of $g(a,t)$ in $a$ shows that the scaled teacher term is asymptotically at least
$$
\int \left[\chi(y) F_*(\lambda/r(y))+(1-\chi(y))/8\right]\,d\nu(y).
$$
Let $\chi\to1$ almost everywhere after taking the lower limit in $B$. The resulting lower bound is (1) upon optimizing over $\lambda$, including the constant choice $\lambda=0$. Using a same-input coupling gives the ordinary length version as well.

## A realization lemma

For a fixed $B$ let $\widetilde R$ be a locally bi-Lipschitz homeomorphism with inverse $\widetilde T$, with $\mathbb E\|\widetilde T(X)\|<\infty$. Put $\widetilde u=|\det D\widetilde R|$ almost everywhere. For real $v=j+\rho\ge0$, $j$ integer, $0\le\rho<1$, define
$$
G(v,z)=(1-\rho)|j-z|+\rho|j+1-z|.
$$
It is 1-Lipschitz in each argument. There are finite piecewise-translation branches with the same $B$ converging to $\widetilde T$ in same-input mean length, for which the TV converges to
$$
\frac1{2B}\int p(\widetilde R(y))
G\!\left(B\widetilde u(y),\frac{Bq(y)}{p(\widetilde R(y))}\right)\,dy. \tag{2}
$$

To prove this, fix a large output cube and partition it into small dyadic blocks $A$. In $\widetilde R(A)$ and $A$ fill the interiors with equal fine cubes of a common mesh. The boundaries have measure zero by local Lipschitz continuity of $\widetilde R$ and the homeomorphism property. Thus the ratio of counts $N/M$ of input to output cubes tends to $|\widetilde R(A)|/|A|$, the average of $\widetilde u$ on $A$. Across $B$ copies of the input cubes, concatenate the lists in seed order and translate each cube to the next output cube cyclically. Every output cube has one of the two adjacent integer multiplicities about $BN/M$, with proportions giving exactly that average. Use the identity elsewhere. This gives finite translation partitions for every positive mesh.

Freeze $p$ on each $\widetilde R(A)$ and $q$ on $A$ at values corresponding to a single point in $A$. For assigned cubes the TV sum with these frozen densities is the expression in (2) with the block-averaged Jacobian and frozen values, up to the vanishing strips. The skipped source and target mass costs at most their sum in the $L^1$ bound regardless of the location of their images. As the dyadic mesh decreases the freezing errors vanish by uniform continuity on the compact, and block averages converge to $\widetilde u$ in $L^1$. Local Lipschitz continuity of $G$ in each argument justifies the limit. The neglected integral outside the large cube tends to zero because $G(v,z)\le v+z$ for nonnegative arguments and both $p(\widetilde R)\widetilde u$ and $q$ are densities. Assigned points are within a block diameter of $\widetilde T(x)$. On omitted compact strips and tails, $\|X\|+\|\widetilde T(X)\|$ is integrable. This proves the claimed mean convergence.

For each fixed $B$, the expected volume movement and the clipped weight error also converge to their values for $\widetilde T$, with the branch Jacobian **still set to one** in the latter expression. This follows from continuity of $u,p,R$ and boundedness of these two integrands. This observation permits choosing the finite realization accuracy much smaller than the scales below.

## Perturbation along the volume gradient

For a fixed finite collection of disjoint compactly supported smooth cutoffs $\chi_j$ in $\Omega$, $0\le\chi_j\le1$, assign a phase profile $\psi_j=P_{c_j}+d_j$ from critical-envelope.md to each support. Set
$$
Z_B(y)=y+\frac1{B^2}
\sum_j \chi_j(y)\,\frac{\nabla u(y)}{u(y)r(y)^2}\,\psi_j(\{Bu(y)\}),
\qquad \widetilde R=R\circ Z_B .
$$
The perturbation vanishes off the supports. For fixed patches its Lipschitz constant is $O(B^{-1})$, so $Z_B$ is a global bi-Lipschitz homeomorphism for large $B$. Its inverse is defined by a contraction. All nontrivial perturbations have compact support. The Lipschitz periodic profiles are differentiable except at finitely many phases, whose inverse images have measure zero.

On one support suppress $j$ and write $t=\{Bu(y)\}$. The determinant expansion, using the trace of the rank-one term, gives
$$
\det DZ_B=1+\frac{\chi(y)}{B u(y)}P_c'(t)+O(B^{-2}),\qquad
B(\widetilde u(y)-u(y))=\chi(y)P_c'(t)+O(B^{-1}). \tag{3}
$$
The remainders are uniform almost everywhere on these fixed patches. In the first equality the rank-one term is $\chi\,\nabla u\,(\nabla u)^\top P_c'(t)/(B u r^2)$. In the second one uses $\widetilde u=u(Z_B)|\det DZ_B|$ and $u(Z_B)=u+O(B^{-2})$.

Since $\widetilde T=Z_B^{-1}\circ T$, replacing $Z_B^{-1}(y)-y$ by $-(Z_B(y)-y)$ incurs $O(B^{-3})$ uniformly from the Lipschitz bound on the perturbation. Therefore
$$
\begin{aligned}
B^2\|Z_B^{-1}(y)-y\|&=\chi(y)|\psi(t)|/(u(y)r(y))+O(B^{-1}),\\
B^2|u(Z_B^{-1}(y))-u(y)|&=\chi(y)|\psi(t)|/u(y)+O(B^{-1}).
\end{aligned}
$$
Multiply by $q$, integrate and divide by $C$. The two limiting costs are respectively
$$
\sum_j\int \chi_j M(c_j,d_j)\,d\nu/r,\qquad
\sum_j\int \chi_j M(c_j,d_j)\,d\nu. \tag{4}
$$
Here $M(c,d)=\int_0^1|P_c(t)+d|\,dt$. The prospective weight error with Jacobian one is $O(B^{-2})$ by compactness, strict positivity and local Lipschitz continuity of $p$ and $R$.

Apply (2). In the scaled expression $B\,\mathrm{TV}/C$, replacing $p(\widetilde R)$ by $p(R)$ costs $O(B^{-1})$. Indeed the difference of the densities is $O(B^{-2})$ on the compact support and zero outside. For a fixed integer multiplicity $k$ use $\big||k p_1-Bq|-|k p_2-Bq|\big|\le k|p_1-p_2|$ and interpolate. By (3), the second argument is now $Bu$ while the first is $Bu+\chi P_c'(t)+O(B^{-1})$. On patches with $\chi=1$, this interpolates with upper-knot fraction $\mu_c(t)$. Off the supports it interpolates with fraction $t$. In transition regions it uses $(1-\chi)t+\chi\mu_c(t)$, always in $[0,1]$. Since $G$ is affine between consecutive integer first arguments, periodic averaging yields the exact scaled limit
$$
\frac16+\sum_j \int\chi_j(y)\left(V(c_j)-\frac16\right)d\nu(y),\qquad
V(c)=\frac16-\frac{c^2}{2}+\frac{2c^3}{3}. \tag{5}
$$
For each $B$ choose a finite realization with TV discrepancy and ordinary length, volume movement and clipped weight discrepancy from the prescribed values all below $B^{-4}$. This is allowed by the fixed-$B$ lemma. In particular $B\epsilon_B\to0$.

## Choosing the patches

For the volume budget, choose the common profile of critical-envelope.md satisfying $M(c,d)=H$, $V(c)=\Phi(H)$. Exhaust $\Omega$ with cutoffs tending to one. Equations (4) and (5) prove sharpness. The construction also gives the Wasserstein assertion since the latter budget can only be smaller and has the same lower bound.

For ordinary length put $H_0=\int (32r)^{-1}d\nu$, allowing $+\infty$. At $H=0$ take no perturbation, yielding $1/6$ as in (1) by $\lambda\to\infty$. When $H\ge H_0$ the profile $c=1/2$ with median centering gives the cost $1/8$. The budget is respected. For a larger finite equality budget the centering can be increased to make $M(c,d)\int r^{-1}d\nu=H$.

When $0<H<H_0$ a positive finite maximizer $\lambda$ exists in (1). The averaged concave function has right derivative $H_0$ at zero by monotone convergence, is bounded above and the penalty tends to $-\infty$. On every compact subinterval of positive $\lambda$, one-sided derivatives under the integral are dominated since for $r<\lambda$ they equal $r^2/[12(r+\lambda)^3]$ and for $r>\lambda$ they equal $1/(32r)$. At $r=\lambda$ the interval between these values is valid. Choose profiles pointwise with median centering and
$$
c(y)=
\begin{cases}
r(y)/(2(r(y)+\lambda)),& r(y)<\lambda,\\
1/2,& r(y)>\lambda,\\
c_*\in[1/4,1/2],& r(y)=\lambda.
\end{cases}
$$
The one-sided optimality inequalities permit a constant $c_*$ on the level set, since $M(c_*,d)$ traverses $[1/96,1/32]$ continuously there. Then
$$
\int M(c(y),d(y))\,d\nu(y)/r(y)=H,\qquad
V(c(y))=F_*(\lambda/r(y))-(\lambda/r(y))M(c(y),d(y)).
$$
The second identity follows by the two elementary formulas for $M$ in critical-envelope.md. Integrating gives (1).

To realize measurable choices, first restrict to a compact regular region carrying all but arbitrarily small $\nu$ mass and arbitrarily small omitted integral of the nonnegative, integrable movement target $M/r$. There $r$ is bounded away from zero. Approximate $c,d$ by finitely many values, retain disjoint compact subsets of the corresponding level sets and use disjoint smooth cutoffs equal to one on them. By regularity choose their neighborhoods to add arbitrarily little mass under both $\nu$ and $\nu/r$ on that region. The omitted complement has the unperturbed profile. Thus (4) and (5) approximate the desired integrals arbitrarily closely. Finally choose a diagonal sequence of increasing patch accuracy with $B$ sufficiently large at each accuracy for the fixed-patch estimates and $B\epsilon_B$ to be within that tolerance. No uniform bound on cutoff derivatives is required across the diagonal.

## Consequences and limits

For either Wasserstein version, the same-input construction attains the inequality-budget infimum. On a strictly decreasing portion of the corresponding limiting function, a strictly smaller subsequential scaled Wasserstein cost would contradict its own lower bound. Thus the two transport costs agree to leading order for attaining sequences in that region. Extra movement on a flat portion need not be visible in the Wasserstein distance.

The theorem requires a full-measure regular region and an absolutely continuous volume law. A teacher with a constant-volume region of positive mass can have persistent lattice-phase effects and is outside this result. The translation partition complexity used for sharpness is unrestricted. In particular, identifying an attainable leading law for these partitions does not demonstrate that a small quantized network can realize it.
