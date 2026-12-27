# T6. Worst-case rates and the price of changing the rounding law

These constructions concern the [strong convergence bound](moment_law.md). They are analytic counterexamples to better uniform rates, not benchmark datasets or evidence of practical superiority. The schedules are allowed by the theorem. No clipping is used on the relevant compact support.

## Sharp power of the time step for every order

Use a one-dimensional velocity $f(x)=x$, evaluated on the input code. At $N$ steps let $\delta=1/N$, $a=1+\delta$, $h_i=a^i h_0$ for $i=0,\ldots,N-1$. Use $h_N=a^N h_0$ as an output reference. All these spacings are within a factor $e$. Choose a smooth compactly supported input density such that $X/h_0\bmod1$ is uniform for each respective $h_0=N^{-m}$, with any positive integer $m$. For example take $X$ to be an independent sum of a unit uniform and a compact smooth bump. The teacher output divided by $h_N$ has the identical uniform phase.

Writing $R_i$ for the student state divided by $h_i$ and $Z_i$ for its random integer code, one has
$$
R_{i+1}=R_i+\lambda(Z_i-R_i),\qquad \lambda=\frac{\delta}{1+\delta}.
$$
The conditional moments $m_j(u)=\sum_n (n-u)^j K_r(u-n)$ are constant for $j<r$, with $m_1=0$. Hence $R_i-R_0$ is a martingale with second moment at most $C N\lambda^2$ for every $i\le N$. Let $z_i=E e^{2\pi i R_i}$. Conditional Taylor expansion gives
$$
z_{i+1}=A_\lambda z_i+
\frac{(2\pi i\lambda)^r}{r!}E[e^{2\pi i R_i}m_r(R_i)]
+O(\lambda^{r+1}),\qquad
A_\lambda=\sum_{j<r}\frac{(2\pi i\lambda)^j}{j!}m_j .
$$
Here $A_\lambda=1+O(\lambda^2)$. The last expectation converges uniformly in $i\le N$ to
$$
c_r=\int_0^1 e^{2\pi i u}m_r(u)\,du
=\int_{\mathbb R}(-z)^r e^{2\pi i z}K_r(z)\,dz ,
$$
since the periodic integrand is bounded and uniformly continuous, and $R_i-R_0\to0$ in probability uniformly. Its absolute value is $r!/(2\pi)^r$ because $\operatorname{sinc}(s)^r$ has a zero of exact order $r$ at $s=1$, with leading coefficient $(-1)^r$. As $z_0=0$ and all $A_\lambda^i=1+o(1)$ uniformly, the recurrence yields
$$
|z_N|=(1+o(1))N\lambda^r .
$$
Testing the real part after a constant rotation gives TV at least $(1+o(1))N^{1-r}/2$. Take $m>r$ to make the spatial term negligible. This exhibits a fixed smooth input density and velocity for which the time exponent cannot be improved even with arbitrarily fine input grids.

## Sharp power of the spatial step

Let $f(x)=(x/2)^2-(x/2)^2=0$. On a state code $q$ use the hidden quantizer on only the first branch of this computation:
$$
V(q)=Q_h(q/2)^2-(q/2)^2.
$$
This is a fixed smooth graph with a redundant cancellation and one hidden quantizer. It is included to test the universal theorem. There is no suggestion it is a typical trained model. Set $h=1/(2k)$, use the same smooth input as above with unit uniform component, and use $N$ equal steps of size $1/N$ with $N$ tending arbitrarily fast to infinity. The teacher is identity. Each step's velocity has magnitude at most $C h(1+|x|)$ on account of bounded rounding displacement. Discrete Gronwall keeps all student states in a fixed compact and the velocity bounded by $C'h$.

For $r\ge3$, the second moment is phase independent, so $E[V(q)\mid q]=r h^2/12$. The mean shift in the final output is exactly $r h^2/12$. A bounded linear test on the common compact gives TV at least $c h^2$, even with arbitrarily many solver steps. No nondegenerate phase-independent unbiased quantizer on the coarse grid has zero conditional variance.

For $r=2$, the mean velocity at an even state index is zero, and at an odd index it is $h^2/4$ since $q/2$ lies at a midpoint. Thus at continuous input $x$ the mean velocity is $(h^2/4)\tau(x/h)$, where $\tau(u)=\mathrm{dist}(u,2\mathbb Z)$. Let $Y_i$ be the pre-update state, $Y_0=X$. The total anticipated drift is $O(h^2)$ and the martingale difference sum has variance at most $C h^2/N$ through any step. Consequently
$$
\sup_{i\le N} E|Y_i-X|/h=O(h+N^{-1/2}).
$$
Use the bounded test $\psi_h(x)=\sin(\pi x/h)$. A one-step Taylor expansion followed by summation gives
$$
E[\psi_h(Y_N)-\psi_h(X)]
=\frac{\pi h}{4N}\sum_{i<N}
E[\cos(\pi Y_i/h)\tau(Y_i/h)]+O(1/N).
$$
The expectation differs by $o(1)$ uniformly from its value at $X$, because the 2-periodic product is Lipschitz. That value is $\int_0^1 u\cos(\pi u)\,du=-2/\pi^2$. If $1/N=o(h)$, final TV is at least $(1+o(1))h/(4\pi)$. In particular **an unbiased activation quantizer with a phase-dependent second moment can lose an entire order** in spatial TV, even when its mean velocity bias is only quadratic in $h$.

For contrast in the time example, at deterministic nearest rounding the full network is a piecewise translation, with limiting absolute derivative 1 on each branch. The teacher $T_N(x)=a^N x$ converges in $C^1$ to $e x$. The student approaches $e x$ uniformly on compacts for $h_0\to0$. For any positive continuous input density the [fixed-seed theorem](multiplicity.md) thus gives a TV floor $1-e^{-1}$ relative to $eX$. The corresponding teacher distributions converge in TV by continuity of dilation in $L^1$, so the same lower bound applies versus $a^N X$. This last argument can also use the compact smooth density above by restricting to points where $p(X)>0$ and approximating with a positive mixture.
