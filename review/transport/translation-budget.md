# How many distinct residual corrections are necessary?

The unrestricted translation partitions used for [the RMS frontier](rms-envelope.md) leave a practical question. If a static activation branch can output only finitely many distinct residual corrections, what scale of this cardinality is needed? This note gives a threshold for attaining the unconstrained frontier. It does not bound circuit size, search time or the cost of representing the partition boundaries.

## Setting and conclusion

Take the ordinary same-input Euclidean squared-error setting of rms-envelope.md. Assume $p$ is the standard Gaussian on $\mathbb R^d$, $R=T^{-1}$ is globally bi-Lipschitz with globally Lipschitz derivative, and $u=|\det DR|$ is $C^3$ with nonzero gradient on a full-measure open set $\Omega$. Require one point where the teacher displacement $V(x)=T(x)-x$ has nonsingular derivative. Continuity supplies an open ball of such points. The weight condition is automatic here under the stated same-input budget. For each uniform seed $i$ let
$$
S_i(x)=x+c_i(x),\qquad m_i=\#\{\text{distinct values of }c_i\},\qquad
\overline m_B=B^{-1}\sum_{i=1}^{B}m_i .
$$
Each $c_i$ is finite-valued and measurable, so each student is a finite collection of translations on measurable pieces. Values on null sets can be ignored.

Write $w=u\|\nabla u\|^2$, $H_0=\int (720w)^{-1}d\nu$, allowing $+\infty$, and $H_B=B^4\mathbb E\|S_I X-TX\|^2/C$. For any $0\le H<H_0$ and positive cardinality caps $M_B$, the following are equivalent.

1. There are such students with $\overline m_B\le M_B$ eventually, $\limsup H_B\le H$, and $B\,\mathrm{TV}(s_B,q)/C\to\Psi_2(H)$, the unconstrained RMS frontier.
2. $M_B/B^{2d}\to\infty$.

The same equivalence holds for a cap $m_i\le M_B$ on every branch. A bounded scaled movement alone requires $\overline m_B=\Omega(B^{2d})$. For $B=2^b$, a fixed-length address per branch able to attain the nonflat frontier requires more than $2db$ bits by a diverging additive term as $b\to\infty$. Any diverging overhead suffices in this ideal map class. A formula generating these offsets can be much smaller than a literal list. The conclusion concerns correction cardinality, not the number of bits required to store a trained network.

## Lower bound from completing the square

Choose a closed ball $K$ with positive source probability $P_0$ in a displacement chart. Let $\sigma>0$ be the smallest singular value of $DV$ at its center, shrinking the ball so that the derivative differs from its center value by at most $\sigma/4$. We can also arrange $T(K)\subset\Omega$. For any $C^1$ perturbation of $V$ whose derivative norm on $K$ is at most $\sigma/4$, the perturbed map $V_*$ expands distances there by at least $a=\sigma/2$. Integrate the derivative difference on the segment between any two points in the ball.

Each inverse image in $K$ of a radius-$r$ output ball has diameter at most $2r/a$, hence probability at most $K_0 r^d$ with $K_0=\sup_K p\cdot\mathrm{vol}(\mathbb B^d)(2/a)^d$. A union bound over the $m_i$ available corrections and averaging over the independent seed show that
$$
\mathbb E\|c_I(X)-V_*(X)\|^2\ \ge\
\kappa\,\overline m_B^{-2/d},\qquad
\kappa=\frac{P_0}2\left(\frac{P_0}{2K_0}\right)^{2/d}. \tag{1}
$$
Indeed use $r=(P_0/(2K_0\overline m_B))^{1/d}$. With $V_*=V$ this proves the elementary movement requirement. The divergence of the overhead on the frontier requires a stronger use of (1).

In the RMS proof, keep the nonnegative square discarded in Young's inequality. For fixed $\lambda>0$ and fixed smooth periodic test $a_B(y)=A(y,Bu(y))$ as in rms-envelope.md, the additional term in the **scaled** lower bound is
$$
\frac{\lambda}{C}\mathbb E\left\|
 B^2(S_I X-TX)+\frac{\nabla a_B(TX)}{2\lambda B}\right\|^2
=\frac{\lambda B^4}{C}\mathbb E\|c_I(X)-V_*(X)\|^2,
\quad
V_*=V-\frac{\nabla a_B\circ T}{2\lambda B^3}.
$$
The perturbation derivative is $O_A(B^{-1})$ on the chart since the test Hessian is $O_A(B^2)$. Thus (1) applies for every sufficiently large $B$, with the **same** $\kappa$ for all fixed test regularizations. Along any subsequence with $H_B$ bounded, taking limits and only then removing the test regularization gives
$$
\liminf\frac{B\,\mathrm{TV}}C\ \ge\
\int F_2(\lambda/w)\,d\nu-\lambda\limsup H_B
+\frac{\lambda\kappa}{C}\liminf B^4\overline m_B^{-2/d}. \tag{2}
$$
For $0<H<H_0$ choose a positive finite maximizing $\lambda$. A subsequence with $\overline m_B/B^{2d}$ bounded would force a strictly positive excess over the claimed frontier. At $H=0$, (1) directly yields divergence. This proves necessity.

## An economical finite translation construction

First fix a finite smooth collection of regular patches in the RMS proof. Smooth the Lipschitz periodic primitives $\psi$ by periodic convolution before taking $B\to\infty$. For each fixed smoothing, the maps $\widetilde R=R\circ Z_B$ are uniformly bi-Lipschitz for large $B$ and their derivatives have a common Lipschitz constant. This is because differentiating $B^{-2}\psi(Bu)$ twice costs at most a constant on the fixed compact. The constants may depend on the patches and smoothing. The smoothed primitives converge uniformly and their first derivatives converge in $L^1$ on a period. The scaled TV objective changes by at most the integrated change of the derivative, by Lipschitz continuity of $G$. The scaled squared movement converges by uniform convergence of the primitives. Thus the original limiting objectives are recovered after removing the smoothing.

Consider a small output cube $A$ of side $h$ and center $y_A$. Put $P$ equal to the image of $A$ under the affine linearization of $\widetilde R$ at $y_A$. Its volume is $\rho |A|$ with $\rho=|\det D\widetilde R(y_A)|$ bounded above and below by positive constants. The actual input block $\widetilde R(A)$ and $P$ have symmetric difference of volume $O(h)|A|$, uniformly for fixed patches and smoothing. Indeed the Taylor error is $O(h^2)$ so the image lies inside an $O(h^2)$ enlargement of $P$. The enlargement costs $O(h)|A|$ by bounded aspect ratios. The volume difference itself is $O(h)|A|$ by integrating the Lipschitz Jacobian. These facts bound both sides of the symmetric difference.

**Equal-volume rearrangement.** Up to null boundaries, $P$ can be rearranged by a bounded number of translations into an axis-aligned box of side lengths $(\rho h,h,\ldots,h)$. Here the bound depends only on dimension and the uniform shape bounds. To see this, orient the edge bases so their determinants are positive. After rescaling by $h$, the basis change matrix lies in a fixed bounded subset of $\mathrm{SL}(d,\mathbb R)$ with bounded inverse. For $d=1$ the result is immediate. For $d\ge2$ write the matrix as a uniformly bounded product of elementary shears, with uniformly bounded shear coefficients. Gaussian elimination with partial pivoting gives this directly. Entries remain bounded through the finitely many steps, and the product of pivot magnitudes is one so each pivot is bounded away from zero. Signed swaps are products of three shears. The residual diagonal is a product of two-coordinate scalings $\operatorname{diag}(t,t^{-1})$, each represented by
$$
\begin{pmatrix}1&t-1\\0&1\end{pmatrix}
\begin{pmatrix}1&0\\1&1\end{pmatrix}
\begin{pmatrix}1&t^{-1}-1\\0&1\end{pmatrix}
\begin{pmatrix}1&0\\-t&1\end{pmatrix}.
$$
For a basis shear adding $s$ times one edge to another, reduce the coordinate along the unchanged edge modulo one to turn the sheared parallelepiped back into the original one. This requires at most $\lceil |s|\rceil+2$ translations. Inverting and composing the finite rearrangements proves the claim without any dependence on $B$ or $h$.

**Seed shifts.** In units of $h$, place the rearranged box on $[0,\rho)\times[0,1)^{d-1}$. On seed $i=0,\ldots,B-1$, reduce its first coordinate $z$ to $\{z+i/B\}$, leaving the other coordinates unchanged. Rescale and translate to $A$. Each branch needs only $\lceil \rho\rceil+2$ translation pieces at this step. At a fixed first output coordinate $t$ the total multiplicity across seeds is
$$
\#\{k\in\mathbb Z:0\le t+k/B<\rho\},
$$
because every integer $k$ has a unique representation $k=Bj-i$ in this seed range. The count equals one of the two neighboring integers bracketing $B\rho$. Its spatial mean is $B\rho$, so the proportions interpolate exactly as in the realization lemma. Crucially, one need not store $B$ separate runs within a block on a single branch.

Use these translations on $P\cap\widetilde R(A)$. On $\widetilde R(A)\setminus P$ use the single translation carrying $\widetilde R(y_A)$ to $y_A$. Real blocks partition the input region even if linearized blocks overlap. Every assignment moves the point by $O(h)$ from $\widetilde T(x)$, including this default translation. Unmatched mass affects the TV estimate even though its location is unrestricted.

## Counting pieces on the whole space

Let $j$ index the output shell $j\le\|y\|_\infty<j+1$, $j\ge0$. Inside each shell $p(\widetilde R)$, $p(R)$, $q$ and their required first derivatives are bounded by $K\exp(-\alpha j^2)$ for suitable $K,\alpha>0$ uniformly at large $B$ for the fixed construction. This follows from Gaussian tails, uniform bi-Lipschitz bounds, bounded derivatives and bounded shift at the origin. The same type of bound holds on a fixed-width enlargement, after decreasing $\alpha$ if needed.

Use unit cubes to tile shells up to integer radius $J_B$ of order $\sqrt{\log B}$ with sufficiently large fixed constant. Set $S_i(x)=x$ outside the complete input region. The omitted Gaussian tail mass and second moment can be made $o(B^{-6})$. In shell $j$, subdivide each unit cube into equal cubes with side within a factor two of
$$
h_j=\min\{B^{-1},\,s_B^* B^{-2}\exp(\gamma j^2)\},
\quad 0<\gamma<\alpha/4,\qquad 0<s_B^*\le1,\quad s_B^*\to0.
$$
Here $s_B^*$ is a mesh parameter, distinct from the student density. The number of cubes is at most a constant times
$$
\sum_{j<J_B}(j+1)^d\left[B^d+(s_B^*)^{-d}B^{2d}\exp(-d\gamma j^2)\right]
=O\big((s_B^*)^{-d} B^{2d}\big). \tag{3}
$$
Every cube costs only a bounded number of translations on each branch.

The mean squared discrepancy from $\widetilde T$ is bounded by a constant times
$$
\sum_{j<J_B}(j+1)^d e^{-\alpha j^2}h_j^2+o(B^{-6})
=O((s_B^*)^2 B^{-4})+o(B^{-6}).
$$
Hence it has no effect on the scaled RMS limit by the $L^2$ triangle inequality. For TV, freezing $p$ at $\widetilde R(y_A)$ on $P$ and replacing the true block by $P$ costs $O(h_j)e^{-\alpha j^2}|A|$ in input mass discrepancy. Pushforward cannot increase this error even if the ignored contributions land outside $A$. Freezing $q$ at $y_A$ costs the same order. For the frozen measures the cost equals the realization formula (2) in per-teacher.md with coefficients frozen at $y_A$. To pass back to the full integral, note that
$$
\frac{p_0}{B}G(B\rho,Bq_0/p_0)
$$
is 1-Lipschitz in $q_0$, $\rho$-Lipschitz in $p_0$ and $p_0$-Lipschitz in $\rho$, by interpolation. Therefore the integrated error is bounded by a constant times $\sum_j(j+1)^d e^{-\alpha j^2} h_j+o(B^{-6})=O(s_B^* B^{-2})+o(B^{-6})$, negligible after multiplication by $B$. The required matching of weights follows from the same-input squared movement and Gaussian source as before.

If $M_B/B^{2d}\to\infty$, choose $s_B^*=(M_B/B^{2d})^{-1/(2d)}$ eventually. For the fixed patch and smoothing accuracy, the count in (3) is $o(M_B)$. Now let accuracy improve sufficiently slowly by a diagonal argument. At each fixed accuracy use all sufficiently large $B$ so the cardinality cap holds and both scaled costs are within a vanishing tolerance of that accuracy's limiting values. This proves sufficiency and the equivalence.

## Interpretation

The cost scale $B^{2d}$ for approximating a full-dimensional residual alone is ordinary vector quantization. The stronger divergent-overhead statement follows from the nonnegative square on the active TV frontier and the shifted residual chart. The upper construction exploits a seed-dependent shift with bounded per-seed pieces. If the teacher residual lies in a lower-dimensional space, or a continuous bypass carries additional state-dependent information, the full-rank lower bound needs modification. Constraints on the number, precision or geometry of neural gates are not represented by the cardinality model.
