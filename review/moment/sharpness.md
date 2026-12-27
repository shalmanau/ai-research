# Independent sharpness constructions for T6

Derived using only the T6 statement and upper proof at commit 1489012. The same compactly supported smooth initial density works for all the examples. Let $X=U+Z$, with $U$ uniform on $[0,1]$ and $Z$ independent with any smooth probability density supported inside $[0,1]$. Thus $X$ has a compactly supported $C^\infty$ density $p$, and $X/h$ is uniform modulo one for every $h=1/m$ with $m$ a positive integer. Likewise $X/h$ is uniform modulo two when $m$ is even. All examples use time one and one spatial dimension, with zero grid translations.

## Exact leading time constant for every r

Use a single fixed linear vector field $f(x)=a x$ with $a>0$, no hidden sites, $N$ equal steps, $\alpha=1+a/N$, and state spacings $h_i=\alpha^{i-1}b$, $b=N^{-r}$. These are deterministic static spacings bounded by $e^a b$. The unquantized terminal state is $\alpha^N X$. Divide both terminal variables by $\alpha^N$, which preserves TV. In the normalized frame $W_i=X_i/\alpha^i$, the student is the same Markov step at each iteration,
$$
W\longmapsto W+\rho(bn-W),\qquad
\Pr(n\mid W)=K_r(W/b-n),\qquad
\rho=\frac{a}{N+a}.
$$
The teacher is identity in this frame. For $t=W/b$ modulo one the induced circle kernel $P$ sends $t$ to $t+\rho(n-t)$ modulo one, using the corresponding lifted code. This is well-defined by lattice equivariance. Denote Haar probability on the circle by $m$. The initial phase is exactly $m$.

For every nonzero integer frequency $\ell$,
$$
\widehat{mP}(\ell)=\int_{\mathbb R}e^{-2\pi i\ell(1-\rho)x}K_r(x)\,dx
=\mathrm{sinc}(\ell(1-\rho))^r
=(-1)^r\left(\frac{\rho}{1-\rho}\right)^r
 e^{-2\pi i\ell r/2}\,\mathrm{sinc}(\ell\rho)^r,
$$
where $\mathrm{sinc}(x)=\sin(\pi x)/(\pi x)$. In the first equality sum over the translated code cells and use that the phase increment is centered on each integer. Let $H_\rho$ be the law modulo one of $r/2+\rho Z_r$, where $Z_r$ is a sum of $r$ independent centered unit uniforms. Zero mass of both sides and Fourier uniqueness give the **exact signed measure identity**
$$
mP-m=(-1)^r(a/N)^r(H_\rho-m). \tag{1}
$$
In particular the sign reverses for odd order. The concentrated component sits at the spline knot phase.

Telescoping,
$$
mP^N-m=(-1)^r N(a/N)^r
\left[\frac1N\sum_{j=0}^{N-1} H_\rho P^j-
      \frac1N\sum_{j=0}^{N-1} m P^j\right].
$$
The second probability in brackets has TV distance at most $N(a/N)^r$ from $m$ by (1) and contraction. The first concentrates at $r/2$ modulo one. Indeed lift the phase chain to the real line. Its increments have conditional mean zero, magnitude at most $r\rho/2$, and cumulative mean square at most $Nr^2\rho^2/4=O(N^{-1})$. Starting from $H_\rho$, Chebyshev's inequality gives probability $1-o(1)$ in an arc of radius $N^{-1/4}$, uniformly in $j\le N$. Haar mass of this arc tends to zero. Hence the TV norm of the bracket tends to one. The phase projection gives the lower bound $(1-o(1))a^r N^{1-r}$ for the two full laws.

The upper constant also matches. In the normalized frame the one-step density from the original $p$ is
$$
p_1(y)=\frac1{1-\rho}\sum_n
 p\!\left(\frac{y-\rho bn}{1-\rho}\right)
 K_r\!\left(\frac{y/b-n}{1-\rho}\right).
$$
Replace the displayed $p$ by $p(y)$. On each active term the difference in argument is at most $r b\rho/2$. Compact support and a bounded number of active codes give $L^1$ error $O(b\rho)$. The remaining expression is $p(y)$ times the density of $mP$ evaluated at $y/b$. The original phase is uniform, so its TV from $p$ is exactly $\mathrm{TV}(mP,m)\le(a/N)^r$. Telescoping the real kernel against the identity for $N$ steps yields a full-law upper bound $N(a/N)^r+O(b)$. Since $b=N^{-r}$,
$$
\boxed{\lim_{N\to\infty} N^{r-1}\,\mathrm{TV}(\mathcal L(X_N),\mathcal L(\alpha^N X))=a^r.}
$$
Thus the time exponent cannot be raised even with a fixed smooth field, a smooth fixed initial law, no hidden rounding, zero offsets, and spacings following a smooth deterministic scale. The statement concerns the worst case over the allowed mesh schedules. No claim follows for a fixed mesh independent of step index.

## A common fixed graph giving both mesh powers

Set $h=1/(2m)$, use any finite partition $(\delta_i)$ of time one and constant state step $h$. In the branch let $q$ denote the rounded input, round the single hidden value $q/2$ at step $h$, then return
$$
V(q)=\big(2Q_h(q/2)-q\big)^2.
$$
This is a fixed smooth graph before inserting the errors. The clean field is identically zero, the graph with hidden additive error $e$ gives $F(q,e)=4e^2$, and $0\le V\le r^2h^2$. The final square is a smooth output. If an additional output quantizer is desired, a step $h^2$ leaves these integer-square outputs unchanged for $r=2$ and preserves the conditional mean and the $O(h^2)$ displacement bound for all higher orders.

For $r=2$, writing $q=hn$, $V(q)=0$ for even $n$ and $V(q)=h^2$ for odd $n$, regardless of the hidden coin at the midpoint. Conditional on $X_{i-1}=x$, the expected velocity is $h^2\psi(x/h)$, where $\psi(t)=\mathrm{dist}(t,2\mathbb Z)$ is the triangular wave of period two. Each trajectory moves by at most $h^2$ over time one. Test the final law with $\sin(\pi x/h)$. The first-order Taylor term of one increment is
$$
\pi\delta_i h\,\mathbb E[\cos(\pi X_{i-1}/h)\psi(X_{i-1}/h)].
$$
The summed Taylor error is $O(h^2\sum_i\delta_i^2)=O(h^2)$. The product of cosine and the triangular wave is Lipschitz, so replacing $X_{i-1}$ by $X$ in all first-order terms costs another $O(h^2)$. By exact uniform phase modulo two,
$$
\frac12\int_0^2\cos(\pi t)\psi(t)\,dt=-2/\pi^2.
$$
The expected sine changes by $-2h/\pi+O(h^2)$. Therefore TV is at least $h/\pi-O(h^2)$ for every time partition. Taking maximum time step $o(h)$ isolates the claimed mesh rate.

For $r\ge3$, the constant hidden variance gives $\mathbb E[V(q)\mid q]=r h^2/3$ independent of $q$. Hence the final mean changes by exactly $rh^2/3$. All paths lie in a fixed bounded interval (for small $h$), so the linear test clipped to this interval gives TV at least $c_r h^2$, uniformly in the time partition. Taking $\max_i\delta_i^{r-1}=o(h^2)$ isolates this mesh rate. Thus increasing the moment order alone cannot generically improve the second mesh power for nonlinear hidden computations.
