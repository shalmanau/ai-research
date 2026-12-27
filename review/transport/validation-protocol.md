# Critical envelope numerical falsifier

Commit before cell LP outcomes. No model checkpoints, H8r or T3 simulation are involved. This is an independent consistency check on the cell optimization in critical-envelope.md. It cannot verify the continuum asymptotics by itself.

For $N$ equal bins of one phase period set $t_j=(j+1/2)/N$. In each bin choose an arbitrary distribution $w_{jk}$ of nearby integer multiplicities relative to the lower integer part of $Bu$, initially $k=-2,\dots,3$. Negative offsets are legitimate when the local volume is large enough. Do not prescribe nearest-neighbor support. Require cyclic primitive values $p_j$ to obey
$$
N(p_{j+1}-p_j)=\sum_k k w_{jk}-t_j,\qquad
\sum_j|p_j|\le NH.
$$
Minimize $\sum_{jk}w_{jk}|k-t_j|/(2N)$. Solve by sparse independent LP. In a separate LP maximize over coefficients $a_j\in[0,1]$ and $L\ge0$ the expression $\sum_j\min(a_jt_j,(1-a_j)(1-t_j))/N-LH$ with periodic adjacent differences bounded by $L/N$. Neither LP imposes the analytic profile.

Use $N=128,512,1024$ and $H$ equal to 0, .00025, .001, .003, .006, 1/96, .012, .02, .027, 1/32 and .05. Additionally widen offsets to $-5,\dots,6$ at $N=512$ for $H=0,.003,.02,.05$. Record primal and dual feasibility, both optima, non-adjacent mass, deviation from the analytic limit and elapsed time. Inspect numerical discrepancies above $10^{-7}$ for feasibility or duality or $3/N^2+10^{-7}$ for analytic convergence. Preserve failures and investigate. The projected error tolerance is a diagnostic, not a proved discretization theorem.
