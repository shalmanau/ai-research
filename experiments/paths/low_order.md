# S3 supplement. A low-order variance prediction

An exploratory estimator defined after S2 outcomes and before any direct S3 scoring. The primary test remains the [direct protocol](direct_protocol.md). We use classical Latin hypercube ANOVA ideas. Priority for general variance decomposition is not claimed.

Write $Z$ for iid Gaussian inputs in a fixed orthogonal basis and $f(Z)$ for a Hilbert feature map for the outcome of interest. For a scalar output $y$, an example is $f_y(t)={\bf1}\{y\le t\}-{\bf1}\{0\le t\}$ in $L^2(\mathbb R)$, whose squared distance is $|y-y'|$. Use a normalized direct sum for a marginal panel. Write $D=\|f(Z)-f(Z')\|^2$ for independent copies and $V=E D/2$. Let $B_j$ be the equal-probability bin of coordinate $j$ in a design of size $m$. Let
$$
h_j=m{\bf1}(B_j=B'_j)-1,\qquad
V_A=-\frac12 E\left[D\prod_{j\in A}h_j\right]
$$
for nonempty $A$. Each $h_j$ is the kernel of projection onto mean-zero functions of that bin. Independence implies the corresponding product projects onto the pure interaction of the bins in $A$. Expanding $D$ therefore shows $V_A$ is the squared norm of that projected outcome, nonnegative, with sum at most $V$. These projections use finite bins, including in the case $m=16$. The exact pair likelihood of distinct rows from a jittered LHS design relative to two iid rows is $\prod_j(1-h_j/(m-1))$. Thus its empirical-mean risk $R$ obeys
$$
mR=V-\sum_j V_{\{j\}}+\sum_{|A|\ge2}\frac{(-1)^{|A|}}{(m-1)^{|A|-1}}V_A .
$$
For $m>2$, setting $H=1-\sum_j V_{\{j\}}/V$ yields
$$
H(1-(m-1)^{-2})\le R/R_{\rm iid}\le H(1+(m-1)^{-1}).
$$
A first-order approximation uses the unbiased centered U-statistic for each $V_j$, aggregated via $\sum_j h_j$. Like S2, division by an estimated iid risk introduces finite-sample bias and an estimated H can fall outside [0,1]. At $m=16$ the *population* remainder is between $-H/225$ and $H/15$. We compare the same predictions with the four directly evaluated designs on the 80 development contexts, with no refitting. This gives no guarantee for a non-jittered midpoint design or a data-adapted rotation. Repetitions share the independent reference, so direct conditional standard errors omit reference variation.
