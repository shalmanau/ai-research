# A sharp precision tradeoff for partially randomized internal sites

This extension uses the exact setting of T6 at 1489012 with small meshes and smooth finite graphs. It addresses a practical question. If one site is deterministic or uses a cheaper randomizer, how much finer must its grid be to preserve the same strong rate? The answer depends on the state interpolation order and the order at that particular site. A finer time solver can interact with hidden rounding, so the criterion has to hold at every ratio of spacings.

## Result

Let the input state use the centered cardinal B-spline quantizer of order $R\ge2$ in T6, at step $h_i\le h$ with $h$ sufficiently small. Put $s=1$ for $R=2$ and $s=2$ for $R\ge3$. At hidden scalar location $j$ of step $i$ let $b_{ij}\le C h_i$. The hidden error has magnitude at most $C b_{ij}$. Given the state code and all preceding hidden draws, require the first $k_j-1$ moments to match those of a fixed, centered reference error of magnitude $O(b_{ij})$ independent of the code and all earlier randomness. Here $1\le k_j\le R$. Order one allows arbitrary bounded deterministic rounding, with zero used as the reference. Order two allows any conditionally unbiased bounded scheme. Higher orders include the corresponding centered spline quantizers, using sums of centered uniforms for the reference. A higher available order may always be reduced to $R$.

Write $\eta_i$ for the time-step length and $\eta=\max_i\eta_i$. The final TV distance to the finite-step teacher satisfies
$$
\boxed{\mathrm{TV}\le C\sum_i\left[
\eta_i h_i^s+\eta_i^R+
\sum_j\left(\frac{\eta_i b_{ij}^{k_j}}{h_i}
+\eta_i^{k_j}(b_{ij}/h_i)^{k_j}\right)\right].} \tag{1}
$$
Under a resolution rule $b_{ij}=O(h_i^{1+\alpha_j})$ for nonnegative $\alpha_j$, the condition
$$
\boxed{\alpha_j\ \ge\ \alpha_*(k_j,R)
=\frac{s(R-k_j)}{k_j(R-1)}} \tag{2}
$$
at each site suffices to retain $O(L(h^s+\eta^{R-1}))$. This power is sharp as a guarantee over all graphs, static grids and ratios. If one site's exponent is lower, a fixed smooth scalar graph using just that site violates the stated rate along a sequence of finer meshes, even with zero teacher field. No lower bound is claimed on each individual architecture.

| State order | Deterministic hidden | Ordinary stochastic hidden | Three-code hidden |
|---:|---:|---:|---:|
| 2 | $O(h_i^2)$ | $O(h_i)$ | $O(h_i)$ |
| 3 | $O(h_i^3)$ | $O(h_i^{3/2})$ | $O(h_i)$ |
| 4 | $O(h_i^3)$ | $O(h_i^{5/3})$ | $O(h_i^{11/9})$ |

At comparable mesh scales, a single deterministic site can prevent convergence altogether. A single ordinary stochastic site can force a first-order mesh error and a first-order time error even behind a three-code state quantizer. These are worst-case facts.

## Proof of the upper bound by replacing sites from the output backwards

Telescope in time against uniform $C^R$ reference densities as in T6. Fix one step, omit $i$, and write $g_q=p\pi_q$ for the clean density weighted by state code $q$. Conditional on $q$ and an entire hidden path, the output density contribution is a translate of $g_q$.

An elementary bound needed below is
$$
\sum_q |D^\ell g_q|(\mathbb R^d)\le C h^{-\ell},\qquad 0\le \ell\le R. \tag{3}
$$
Here $|D^\ell|$ means the sum of total variations of the distributional derivatives of that order, including their singular parts. For the unscaled one-dimensional spline $K_R$, derivatives through order $R-1$ are compactly supported integrable functions and the $R$th derivative is a finite signed sum of atoms. This follows by differentiating each box once in the convolution. Tensor products and scaling show an order-$\ell$ derivative of $\pi_q$ costs at most $C h^{d-\ell}$ per code. Multiplying by the smooth compact $p$ preserves the bound. There are $O(h^{-d})$ relevant codes. Comparable diagonal scales only change constants.

Replace actual hidden errors by reference errors, **starting with the last site and moving backwards**. Thus, when replacing site $j$, the past is unchanged and the later reference draws are independent. Condition on $q$, past draws and the independent later draws. Regard the current scalar error $e$ as a variable. The density contribution is
$$
G(e)(y)=g_q(y-\eta F(q,e_{\rm past},e,e_{\rm future})).
$$
Smooth $g_q$ by convolution with an approximate identity for this argument. Its derivative $L^1$ norms up to order $R$ are then bounded by the measures in (3). For $k=k_j$, the chain rule, translation invariance and fixed-graph smoothness give
$$
\sup_{|e|\le C b_j}\|G^{(k)}(e)\|_1
\le C\sum_{\ell=1}^k\eta^\ell |D^\ell g_q|(\mathbb R^d).
$$
All derivatives here act on the translated density and the smooth graph with externally supplied errors. No derivative of the hidden sampling law occurs. Taylor expansion in $e$ through order $k-1$ cancels upon comparing the conditional laws by moment matching. Each remainder costs at most $C b_j^k$ times the last display. Average over the conditioning variables, sum over $q$ and remove the smoothing by $L^1$ continuity. By (3) the cost is
$$
C b_j^k\sum_{\ell=1}^k(\eta/h)^\ell
\le C\{\eta b_j^k/h+\eta^k(b_j/h)^k\}.
$$
The last inequality is valid whether $\eta/h$ is smaller or larger than one. The order-$R$ derivative in (3) is the reason no extra loss occurs at $k=R$.

After all replacements, the hidden errors are independent additive perturbations with fixed centered moments of every order, bounded by $O(h)$; in particular this includes zero perturbations. The state interpolation proof in T6 then applies with order $R$ and costs $O(\eta h^s+\eta^R)$. The graph assumptions of T6 are needed uniformly for all small externally supplied errors. Telescoping and the uniform bound on the number of sites give (1).

With $b_j/h=O(h^\alpha)$ the first error term is $O(\eta h^{k-1+\alpha k})$. At (2), $k-1+\alpha k-s=(k-1)(1-s/(R-1))\ge0$. The second term at equality is
$$
\eta^k h^{s(R-k)/(R-1)}
=\eta\,(\eta^{R-1})^{(k-1)/(R-1)}(h^s)^{(R-k)/(R-1)}
\le\eta\,(\eta^{R-1}+h^s).
$$
Larger exponents only reduce the terms for $h\le1$. This proves sufficiency without any ratio restriction.

## Sharpness for every hidden order

Use the smooth initial law and uniform phase modulo two of sharpness.md. Let $h=1/(2m)$, take $N$ equal steps of length $\eta=1/N$ and choose $N\asymp h^{-s/(R-1)}$. Choose an odd positive integer $M\asymp h^{-\alpha}$ and $b=h/M$. For input code $q=hn$, use the single hidden quantizer on $q/2$ and set
$$
V(q)=a\big(Q^{(k)}_{b,\beta}(q/2)-q/2\big),\qquad a>0.
$$
This fixed smooth pre-quantization graph has teacher $f=0$. Its conditional error, divided by $b$, depends only on the parity of $n$ since $Mn/2$ is integer or half-integer. Let $\psi_R(t)$ be the probability of an odd code under the state rounding at phase $t=x/h$. It is a bounded Lipschitz function of period two, with
$$
\frac12\int_0^2 e^{i\pi t}\psi_R(t)\,dt=-\frac12(2/\pi)^R. \tag{4}
$$
This follows by periodizing $K_R$ at odd integers and taking its Fourier coefficient at frequency $1/2$.

### Bounded deterministic rounding

For $k=1$ use nearest rounding with $\beta=1/4$. The hidden error divided by $b$ is $-1/4$ at even codes and $1/4$ at odd codes. No ties occur. The phase update is $t\mapsto t+\eta a(b/h)\xi$ with $\xi=\pm1/4$ and conditional mean $(2\psi_R(t)-1)/4$. The total phase movement is bounded by $a b/(4h)$. Expand the sine test by one step and replace the phase in the first-order term by the initial phase using Lipschitz continuity as in sharpness.md. Equation (4) gives
$$
\mathbb E[\sin(\pi t_N)-\sin(\pi t_0)]
=-\frac{\pi a b}{4h}(2/\pi)^R+O((a b/h)^2).
$$
For fixed sufficiently small $a>0$, TV is therefore at least a constant times $b/h$, even when $\alpha=0$. This violates the claimed base rate whenever $\alpha<s=\alpha_*(1,R)$.

### Fresh randomization of order $2\le k<R$

Use the centered spline law of order $k$. With $\xi$ denoting its scalar error divided by $b$, write $M_k(v)$ for the conditional $k$th moment at phase $v$. Its nonzero integer Fourier coefficients are
$$
\widehat M_k(\ell)=\int(-x)^k K_k(x)e^{-2\pi i\ell x}\,dx
=\frac{k!(-1)^{k\ell}}{(2\pi i\ell)^k}.
$$
The first equality follows by periodization and the second from the zero of order $k$ of $\mathrm{sinc}^k$ at $\ell\ne0$. Thus the continuous function $M_k(\beta+1/2)-M_k(\beta)$ is not identically zero because its first Fourier coefficient is nonzero. Fix a $\beta$ for which its value $A_k$ is nonzero. For example $\beta=0$ works at even $k$ and $\beta=1/4$ at odd $k$ by the same series (a fixed-sign odd sum or an alternating odd sum). Conditional on $t$, the first $k-1$ moments of $\xi$ are constants with first moment zero, and
$$
\mathbb E[\xi^k\mid t]=M_k(\beta)+A_k\psi_R(t).
$$

Write $z=\eta a b/h$. The lifted phase chain has centered increments $z\xi$ with bounded second moment. Hence $\mathbb E|t_j-t_0|\le C\sqrt N z=o(1)$ for every $j\le N$. Let $m_j=\mathbb E e^{i\pi t_j}$. Taylor expansion through degree $k$ gives
$$
m_{j+1}=D_z m_j+\frac{(i\pi z)^k}{k!}A_k\,\mathbb E[e^{i\pi t_j}\psi_R(t_j)]+O(z^{k+1}),
$$
where $D_z=1+O(z^2)$ includes all phase-independent moments, including the $M_k(\beta)$ term. The expectation in the forcing converges uniformly in $j$ to (4) by Lipschitz continuity, and $D_z^j=1+o(1)$ uniformly since $Nz^2\to0$. The initial $m_0$ is zero. Consequently
$$
\frac{m_N}{Nz^k}\ \longrightarrow\
-\frac{(i\pi)^k}{2 k!}A_k(2/\pi)^R\ne0.
$$
A bounded sine or cosine test gives TV at least $c\,\eta^{k-1}(b/h)^k$. By the choices of $\eta$ and $b$, this is of order $h^{s(k-1)/(R-1)+\alpha k}$, exceeding the proposed base order $h^s$ precisely when $\alpha<\alpha_*(k,R)$. This proves necessity.

## Deterministic state coordinates

The smooth-state interpolation in T6 cannot be removed in general. In the linear example of sharpness.md, replace the state quantizer by nearest deterministic rounding. The normalized phase relative to the nearest integer is multiplied by $1-\rho$ at every step and stays in the same nearest cell. The final phase is supported on centered arcs of total length $(1-\rho)^N\to e^{-a}$ within a period. The clean phase is uniform. Thus TV is at least $1-e^{-a}-o(1)$ independently of the vanishing mesh. Add an independent block with arbitrarily many freshly randomized sites and project onto this coordinate to obtain the same obstruction in a partially rounded state.

Conversely, an exactly unused coordinate need not be rounded. If the branch consumes only a fixed full-row-rank projection $L_i x$ and all subsequent randomness depends only on the rounded projected code, complete the projection to an invertible linear change of coordinates with uniformly bounded norm and inverse (assuming the nonzero singular values of $L_i$ stay uniformly bounded above and below). In these coordinates the state basis functions depend only on the consumed coordinates. Their derivative estimates (3) and the original Taylor analysis still hold, with bounded support in the remaining coordinates provided by $p$. The velocity may update all coordinates. This observation does not extend to an arbitrary hidden quantizer fed an untreated continuous coordinate.

## A caveat on variable meshes

The necessary examples use commensurate mesh schedules and allowed static offsets. They rule out better uniform guarantees. They do not predict typical accuracy under learned or deliberately decorrelated meshes. The comparison fixes smoothness and the number of hidden sites and takes mesh bounds small enough for all surrogate errors to remain in the stipulated neighborhoods.
