# The exact tradeoff at the critical movement scale

This note strengthens [the two endpoint bounds](growing-seed.md). It was derived on 27 December 2026 UTC. It is an internal mathematical result requiring independent review and a prior-art check. The maps used for sharpness can have arbitrarily many pieces.

## Statement

Let $X$ have strictly positive continuous density $p$ on $\mathbb R^d$, $T$ be a $C^1$ diffeomorphism, $R=T^{-1}$ and $J=|\det DT|$. Write $q$ for the teacher density of $T(X)$. For integer $B\to\infty$ the student has a uniform seed $I$ in $\{1,\ldots,B\}$ independent of $X$. Its branches $S_i$ are piecewise Lipschitz on countable measurable partitions with absolute Jacobians $D_i(x)$ finite and positive almost everywhere. Write $s_B$ for the mixture density. Branches may depend on $B$.

For a positive finite measurable function $D$ define
$$
u(y)=D(Ry)/J(Ry),\qquad U=u(TX),\qquad C=\mathbb E[1/U],\qquad
h_B=\mathbb E|u(S_I X)-u(TX)|.
$$
Assume $U$ has a density, $C<\infty$, and
$$
B\epsilon_B\to0,\qquad
\epsilon_B=\mathbb E\min\left(1,\left|1-\frac{p(R(S_I X))D_I(X)}{p(X)D(R(S_I X))}\right|\right).
$$
For any finite $H\ge0$, if $\limsup B^2h_B/C\le H$, then
$$
\boxed{\liminf_{B\to\infty}\frac{B\,\mathrm{TV}(s_B,q)}{C}\ \ge\ \Phi(H)},\qquad
\Phi(H)=
\begin{cases}
\frac16-\frac{(12H)^{2/3}}8+H,&0\le H\le \frac1{96},\\
\frac5{32}-H,&\frac1{96}\le H\le\frac1{32},\\
\frac18,&H\ge\frac1{32}.
\end{cases} \tag{1}
$$
This is the sharp universal lower bound. For **every** $C>0$ there is a fixed one-dimensional Gaussian source and a fixed $C^{1,1}$ bi-Lipschitz teacher with $D=1$ such that every finite $H$ admits a sequence of finite piecewise-translation students attaining both $B^2 h_B/C\to H$ and $B\,\mathrm{TV}/C\to\Phi(H)$. The same example has $B^2\,\mathbb E|S_I X-TX|/C\to H$. Thus the bound is sharp also for ordinary mean displacement when $u$ is 1-Lipschitz. All limits hold in particular for $B=2^b$.

The lower bound addresses general maps satisfying the assumptions. The sharpness example establishes the best possible universal inequality. No claim is made that every fixed teacher or a given neural architecture achieves this curve. At budget inequality the Pareto frontier stops at $H=1/32$. Larger *equalities* can be achieved by spending movement without further reduction in TV.

## Lower bound via periodic coefficients

Write $t=\{z\}$ and $g(a,t)=\min(at,(1-a)(1-t))$. The T1 lattice inequality at $\lambda=1$ gives, for any measurable $a(y)\in[0,1]$,
$$
\mathrm{TV}(s_B,q)\ \ge\
\mathbb E\frac{g(a(TX),\{BU\})}{BU}
-\mathbb E|a(S_I X)-a(TX)|-\epsilon_B. \tag{2}
$$
For completeness the output anchor is $r(y)=p(Ry)/(B D(Ry))$. The incoming weight is $w_i(x)=p(x)/(B D_i(x))$. For each output fix $a,r$ and consider
$$
F(v)=\max_{j\ge0,\ j\in\mathbb Z}\{a j r-(jr-v)_+\}=av-rg(a,\{v/r\}).
$$
It is nondecreasing, 1-Lipschitz and superadditive by summing optimizing integers and using subadditivity of positive part. Hence $(s_B-q)_+\ge\sum_j F(w_j)-F(q)$ where $j$ here ranges over incoming preimages, counted with their seeds. The area formula gives $s_B=\sum_j w_j$ almost everywhere. Divide each term by its corresponding density or preimage weight when integrating. The student subtraction satisfies $rg(a,\{w/r\})/w\le\min(1,|1-r/w|)$. Also $q/r=Bu$, proving (2).

Choose $a(y)=A_L(Bu(y))$ with $A_L$ periodic of period one and Lipschitz constant $L$. On $0\le t\le1/2$ use
$$
A_L(t)=\min\{1-t,\tfrac12+Lt,\tfrac12+L(\tfrac12-t)\},
\qquad A_L(1-t)=1-A_L(t).
$$
For $L\le1$ the first entry never lowers the other two. For $L\ge1$ the third entry never lowers the first, and the change between the first two occurs at $t=1/(2(1+L))$. In both cases the displayed coefficient is $L$-Lipschitz on the circle. Since $A_L(t)\le1-t$ in the first half, direct integration gives
$$
F_*(L)=\int_0^1g(A_L(t),t)\,dt
=2\int_0^{1/2} t A_L(t)\,dt
=\begin{cases}
\frac18+\frac L{32},&0\le L\le 1,\\
\frac16-\frac1{24(1+L)^2},& L\ge1.
\end{cases}
$$
For any bounded periodic Riemann-integrable $f$, $\mathbb E[f(BU)/U]\to C\int_0^1 f$ by approximating the integrable density $p_U(u)/u$ in $L^1$ by step functions of compact support. The middle penalty in (2) is at most $LBh_B$. Multiply by $B/C$, take a lower limit and maximize $F_*(L)-LH$ over $L\ge0$. For $H\ge1/32$ take $L=0$, for $1/96\le H\le1/32$ take $L=1$, and for $0<H<1/96$ take $L=(12H)^{-1/3}-1$. At $H=0$ let $L$ grow after the limit. This proves (1).

## Profiles for attaining the curve

Fix $0\le c\le1/2$ and let $t\in[0,1]$. Define
$$
P_c(t)=-\tfrac12\min(t,1-t,c)^2,\quad
\mu_c(t)=t+P_c'(t)=
\begin{cases}
0,&t<c,\\
t,&c<t<1-c,\\
1,&t>1-c.
\end{cases}
$$
Values at breakpoints do not matter. Extend $P_c$ periodically. The variable $\mu_c$ will specify the fraction of a small region that takes the upper of two consecutive integer multiplicities. Set $\psi=P_c+d$ where $d=\min(c,1/4)^2/2$ centers $P_c$ about its median. Define the mean movement and TV cost
$$
M(c,d)=\int_0^1|\psi(t)|\,dt,\qquad
V(c)=\tfrac12\int_0^1[(1-\mu_c(t))t+\mu_c(t)(1-t)]\,dt.
$$
With this choice of $d$,
$$
M(c,d)=
\begin{cases}
2c^3/3,&0\le c\le1/4,\\
c^2/2-2c^3/3-1/96,&1/4\le c\le1/2,
\end{cases}
\qquad V(c)=1/6-c^2/2+2c^3/3.
$$
Thus $M$ ranges continuously from 0 to $1/32$ and $V=\Phi(M)$. For $H>1/32$, take $c=1/2$ and increase $d$ above $1/32$ until $M(c,d)=H$. This is possible by continuity and divergence of $M$ as $d\to\infty$. The TV cost remains $1/8$.

## Teacher and a nearby monotone map

Take the standard normal density on the entire real line. For a fixed $a>0$, set
$$
u(y)=a+\mathrm{dist}(y,a\mathbb Z),\qquad R(y)=\int_0^y u(t)\,dt,\qquad T=R^{-1}.
$$
With $D=1$ this agrees with the earlier definition of $u$. Its slopes are $\pm1$ off the countable set $K=(a/2)\mathbb Z$ of corners. The teacher is $C^{1,1}$ and bi-Lipschitz. Since $T(X)$ has a density and $u$ is piecewise affine with nonzero slopes, $U$ has a density. Here $C=\int p(R(y))\,dy$ lies between $2/(3a)$ and $1/a$. This integral is continuous in $a>0$ by dominated convergence on each compact interval of positive $a$, using $|R(y)|\ge a|y|$. Hence any desired $C>0$ is possible.

Select the profile for $H$ as above. Write $\sigma(y)=u'(y)$ off $K$ and zero on $K$, and $\chi_B(y)=\min(1,B\,\mathrm{dist}(y,K))$. Define
$$
\widetilde R(y)=R(y)+B^{-2}\sigma(y)\chi_B(y)\psi(\{Bu(y)\}),\quad
\widetilde T=\widetilde R^{-1},\quad \widetilde u=\widetilde R'.
$$
The cutoff makes the perturbation continuous through sign changes and globally Lipschitz. Uniformly $|\widetilde R-R|=O(B^{-2})$ and $|\widetilde u-u|=O(B^{-1})$ almost everywhere. Hence $\widetilde R$ is increasing and bi-Lipschitz for large $B$. Away from the $1/B$-neighborhood of $K$ one has exactly
$$
B\widetilde u(y)=\lfloor Bu(y)\rfloor+\mu_c(\{Bu(y)\})\quad\text{a.e.} \tag{3}
$$
The exceptional neighborhood has vanishing measure weighted by $p(R(y))\,dy$, by dominated convergence.

Change variables $x=\widetilde R(y)$. The uniform Taylor remainder for $T$ at $R(y)$ gives
$$
T(\widetilde R(y))=y+\frac{\widetilde R(y)-R(y)}{u(y)}+O(B^{-4}).
$$
Also $\int |p(\widetilde R(y))-p(R(y))|\,dy=O(B^{-2})$. Indeed, if $|\widetilde R-R|\le\eta$, integrate $\int_{R(y)-\eta}^{R(y)+\eta}|p'(z)|dz$ in $y$ and use $R'\ge a$. Consequently
$$
B^2\,\mathbb E|\widetilde T(X)-T(X)|=
\int p(R(y))|\psi(\{Bu(y)\})|\,dy+o(1)\to C\,M(c,d).
$$
The final convergence is the same periodic averaging used in the lower bound. Since $u$ is linear of slope $\pm1$ off $K$, replacing the displacement by $|u(\widetilde T X)-u(TX)|$ changes its scaled expectation by $o(1)$. The two distances agree except near corners, and the scaled difference is uniformly bounded there.

## Realization with finite piecewise translations

For each $B$, partition $[-B,B]$ into finitely many output intervals $A$ of length $\ell\le B^{-3}$, fine enough that the secant slope $\bar u_A=|\widetilde R(A)|/\ell$ differs from $\widetilde u$ by at most $B^{-3}$ almost everywhere on each interval. Such a finite refinement exists because $\widetilde u$ is piecewise smooth with finitely many breakpoints on this compact. Split $A$ into consecutive subintervals of lengths $(1-\rho)\ell,\rho\ell$ where $k+\rho=B\bar u_A$, $k$ integer and $0\le\rho<1$. Give these the respective multiplicities $m=k,k+1$, omitting zero-length subintervals. Split the input block $\widetilde R(A)$ correspondingly into lengths $m\ell'/B$ for each output subinterval of length $\ell'$. The lengths add up exactly.

Each such input segment has $m$ slots of width $\ell'/B$, the output segment $B$ slots of the same width. For seed $i=0,\ldots,B-1$, translate input slot $j=0,\ldots,m-1$ onto output slot $(i+j)\bmod B$. Across all seeds each output slot has exactly $m$ incoming preimages. Set $S_i(x)=x$ outside the complete input region. This is a finite piecewise translation, with Jacobian 1 almost everywhere. Unassigned endpoints of measure zero may be fixed arbitrarily.

Inside the blocks $S_i(x)$ and $\widetilde T(x)$ lie in the same interval of width at most $B^{-3}$. The Gaussian tail outside $\widetilde R([-B,B])$ and its first moment are smaller than any inverse power of $B$. Hence the two scaled movements have the same limits as above. On the blocks $|R(S_i x)-x|=O(B^{-2})$ uniformly. The weight error satisfies $\epsilon_B=O(B^{-2})$ by multiplying through by $p(x)$, bounding $|p(R(S_i x))-p(x)|$ by the integral of $|p'|$ near $x$ and including unit tail charges. All smoothness constants may depend on the fixed $C,H$.

At almost every output point $y$ in a subinterval of multiplicity $m$ the incoming positions differ from $R(y)$ by $O(B^{-2})$. Their weights are $p(x)/B$. Since $m/B$ is uniformly bounded, replacing their sum by $(m/B)p(R(y))$ costs only $O(B^{-2})$ in integrated absolute error, by the same derivative estimate. Add the negligible contribution from the default tail map and the teacher tails. Thus
$$
B\,\mathrm{TV}(s_B,q)=
\tfrac12\int_{-B}^B p(R(y))\,|m(y)-Bu(y)|\,dy+o(1).
$$
For real $v=j+\rho$ with $j$ integer, $0\le\rho<1$, put
$$
G(v,z)=(1-\rho)|j-z|+\rho|j+1-z|.
$$
It is 1-Lipschitz in each argument. The preceding integral is unchanged up to $o(1)$ on replacing $|m(y)-Bu(y)|$ by $G(B\widetilde u(y),Bu(y))$. To see this, freeze $Bu$ and $p(R)$ within each interval $A$. The former oscillates by at most $B^{-2}$. The latter has summed length-weighted oscillation at most $B^{-3}\|p'\|_1$. With frozen values the subinterval proportions integrate exactly to $G(B\bar u_A,\cdot)$. Replacing $B\bar u_A$ by $B\widetilde u$ costs at most $B^{-2}$ pointwise. All unweighted integrands multiplied by $p(R)$ are uniformly bounded before that multiplication. By (3) and negligible corner neighborhoods, the limit is $C\,V(c)=C\,\Phi(H)$. This proves simultaneous attainment and (1).

## Scope

For the specific Gaussian examples and translation branches, $\epsilon_B$ is automatically small whenever ordinary mean displacement is $O(B^{-2})$. Indeed $R$ is Lipschitz. On $|X|\le\sqrt{6\log B}$ and $|R(S_I X)-X|\le1$, the clipped density-ratio error is bounded by a constant times $(1+\sqrt{\log B})|R(S_I X)-X|$. This follows from the quadratic log-density and $\min(1,|1-\exp t|)\le2|t|$. Larger movements are controlled by their mean, and the Gaussian tail is $o(B^{-1})$. This removes an additional approximation condition for that class. It does not justify removing the weight assumption for general maps.

The construction controls movement of the same input. It does not equate $h_B$ with a Wasserstein distance for arbitrary students. A finite-bit source with no continuous latent, arbitrary adaptive branch weights and nonuniform external randomness require separate models. No throughput, trainability or compact implementation claim follows.
