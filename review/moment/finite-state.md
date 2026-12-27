# Finite random bits at the state interpolator

The T6 state kernel assumes exact real-valued probabilities. Here is a quantitative obstruction and a nearly matching upper bound when ordinary stochastic rounding uses $M$ equiprobable random outcomes per scalar. The latent input and residual skip are still continuous. Finite-precision state updates require a different model.

## Main comparison for ordinary stochastic rounding

Replace the probability $t$ of the upper code at phase $0\le t\le1$ by $p_M(t)=\mathrm{round}(Mt)/M$. Equivalently compare $t$ with a uniform draw among the $M$ midpoint probabilities. Use fresh independent draws. For $M=2^b$ this uses exactly $b$ unbiased bits. Keep the hidden kernels as in T6. On top of the ideal T6 bound the additional TV is at most
$$
C\min\left(1,\frac{\sqrt{N\log(eM)}}{M}\right) . \tag{1}
$$
This holds uniformly in all permitted state spacings and time-step sizes. Conversely, for $N$ equal steps there are uniformly smooth linear fields, no hidden sites and state steps $O(N^{-2})$ for which the TV from the clean finite-step teacher is at least
$$
c\min(1,\sqrt N/M). \tag{2}
$$
The field is allowed to vary with $N,M$ in (2), within the same uniform bounds. This is a minimax obstruction. For a fixed small positive field strength it also yields a fixed nonzero error whenever $M\le\sqrt N$. Thus preserving the uniform $O(1/N)$ rate at these fine meshes requires $M=\Omega(N^{3/2})$, and $M$ of order $N^{3/2}\sqrt{\log(eN)}$ suffices. The small logarithmic gap is open.

## A sequential affinity bound

Let $P$ denote the ideal joint path law, $Q$ its finite-state probability approximation, including the sampled code histories. At stage $j$ condition on the past, and let $a_j=1-\sum_c\sqrt{p_j(c)q_j(c)}$ for the current conditional probabilities. Conditional laws of all other variables are the same in both programs given this history and the current code. Set $A=\sum_j\mathbb E_P a_j$. Absolute continuity of $P$ with respect to $Q$ is not assumed. Under $P$ write $Z_j=\prod_{i\le j}\sqrt{q_i(c_i)/p_i(c_i)}$, $Z_0=1$, and stop at the first $Z_j\ge2$ or at the last stage, denoting that time by $\tau$. Conditional expectation gives $\mathbb E[Z_j\mid{\cal F}_{j-1}]=Z_{j-1}(1-a_j)$ and $\mathbb E[Z_j^2\mid{\cal F}_{j-1}]\le Z_{j-1}^2$. Therefore $1-\mathbb E Z_\tau\le2A$ and $\mathbb E(1-Z_\tau)^2\le4A$. The chance of hitting the upper barrier is at most $4A$. On paths without a hit use $(1-Z_{\rm last}^2)_+\le2|1-Z_\tau|$. The positive-part likelihood formula then gives $\mathrm{TV}(P,Q)\le4A+4\sqrt A$. This also bounds the output laws by data processing. No exploding likelihood ratios or a lower bound on the smallest representable probability are needed.

For the two adjacent state choices, the conditional affinity loss is at most a constant times
$$
\min(t,1/(M^2t))+\min(1-t,1/(M^2(1-t))),
$$
using squared differences of square roots, with the values at zero defined by continuity. The integral over a phase period is $O(\log(eM)/M^2)$.

It is important that only the **ideal** path density is needed here. Although its high derivatives need not be controlled after many steps, it has bounded support and uniformly bounded supremum. Bounded support follows from the same compact growth argument as T6 and $O(h)$ perturbations in velocity for small meshes. For the supremum, in the exact translation identity at $T(x)$ every contributing code satisfies $|q-x|\le C h$. Thus
$$
\sum_{q\ \mathrm{relevant}}\mathbb E\pi_q(x-\eta E_q(x))
\le\sum_q\pi_q(x)+C\eta=1+C\eta ,
$$
since the state kernels have Lipschitz bound $C/h$, the shifts have size $O(\eta h)$ and the number of relevant codes is bounded. Multiplying the incoming supremum by this factor and iterating proves the bound. Taking the phase integral on this fixed compact now yields $\mathbb E_P a_j\le C\log(eM)/M^2$ for a state scalar. Input draws at a step depend only on the current state and are conditionally independent. Their number per step is bounded. The path inequality proves (1).

## Lower bound from a high-frequency phase test

Use the normalized linear example of sharpness.md with $R=2$ and $a=c_0\min(1,\sqrt N/M)$ for a sufficiently small fixed $c_0>0$. As there, $\rho=a/(N+a)$ and the initial phase law is uniform on the unit interval. The phase stays within that interval and evolves by
$$
t\ \longmapsto\ (1-\rho)t+\rho Y,\qquad
\Pr(Y=1\mid t)=p_M(t).
$$
Write $P_M$ for this kernel, $P$ for the ideal kernel with success probability $t$, and $m$ for uniform probability. The density of $mP_M$ is at most $1/(1-\rho)$. Indeed, where the two affine images overlap the density numerator is
$$
1-p_M(y/(1-\rho))+p_M((y-\rho)/(1-\rho))\le1
$$
by monotonicity. Elsewhere only one weight appears. Thus by contraction $\mathrm{TV}(mP_M^j,m)\le j\rho/(1-\rho)\le a$ for $j\le N$.

Test $F(t)=e^{2\pi i M t}$ and put $\theta=2\pi M\rho$. The ideal update has conditional mean increment zero in the phase, so $\|PF-F\|_\infty\le\theta^2/2$, and the actual difference is exactly
$$
(P_M-P)F=F(t)e^{-i\theta t}(e^{i\theta}-1)(p_M(t)-t).
$$
Its supremum is at most $\theta/(2M)=\pi\rho$. Moreover
$$
\int F(t)(p_M(t)-t)\,dt=-\frac{i}{2\pi M},
$$
where the integral is over one period. This follows by scaling to $M$ copies of the rounding sawtooth and integrating $-t e^{2\pi i t}$ over $[-1/2,1/2]$. Hence the real part of $\int(P_M-P)F\,dm$ is $\rho+O(\theta\rho)$. The ideal integral $\int(PF-F)\,dm=\mathrm{sinc}(M(1-\rho))^2$ is nonnegative.

When replacing $m$ in the one-step increment by $mP_M^j$, the change in its real part is at most $2a(\theta^2/2+\pi\rho)$. Since $\theta\le2\pi c_0/\sqrt N$ and $a\theta^2/\rho\le4\pi^2 c_0^2$, choosing $c_0$ small ensures the real increment is at least $\rho/2$ uniformly in $j,N,M$. Summing gives $\mathrm{TV}(mP_M^N,m)\ge N\rho/4$, proving (2) by projecting the full laws. The code choices are exactly the midpoint implementation. This is not a claim about arbitrary finite randomness programs.

## Other state orders

For scalar $K_R$ with $R>2$, rounding its cumulative probabilities to the nearest $1/M$ changes each code probability by at most $1/M$ and preserves exact zeros. For a code of original mass $p$, its squared root discrepancy is $O(\min(1/M,1/(M^2 p)))$ by nonnegativity. Near either support endpoint the B-spline mass vanishes as distance to the endpoint to the power $R-1$, and on compact interior segments it is bounded away from zero. The same integrated estimate gives per-step affinity loss $O(M^{-R/(R-1)})$ and an additional TV bound
$$
C\min\{1,N/M,\sqrt N\,M^{-R/(2(R-1))}\}.
$$
The middle term is the elementary one-step coupling bound. These higher-order upper bounds need not be sharp. The matching lower argument above uses the exact sawtooth in the first conditional moment specific to the two-code implementation.
