# Two rounds of exact interval queries

We use the conventions of [the minimum fixed list](minimal.md). The first round requires just the probabilities that windows of length $k$ or $k+1$ contain only ones. A second round restricted to a data-dependent subinterval suffices for the full sharp endpoints in the presence of exact singletons. This procedure makes no use of trajectory observations.

The lower inequality follows by applying [Eryılmaz’s short-horizon identity](https://dml.cz/bitstream/handle/10338.dmlcz/145891/AplMat_61-2016-5_3.pdf) on overlapping blocks of length at most $2k$. The upper inequality is a [Hunter tree bound](https://doi.org/10.2307/3212481). The question addressed below is whether both can be attained globally, for each compatible pair of lists. See [prior art](../../literature/run_review.md).

## A linear-size measurement family with a closed-form answer

For $0\le i\le H-k$, write

$$
\alpha_i=q^1_{i,i+k-1}-q^1_{i-1,i+k-1},\qquad
\beta_{i+k}=q^1_{i,i+k-1}-q^1_{i,i+k}.
$$

Terms beyond the horizon are zero. The first is the probability of a qualifying maximal run beginning at $i$, and the second is the probability of one ending just before $i+k$. Both sum to the expected number $M$ of qualifying runs. Conversely their two lists determine all length-$k$ and length-$(k+1)$ one-queries. Recover the first length-$k$ value from $\alpha_0$, the first length-$(k+1)$ value by subtracting $\beta_k$, and then the second length-$k$ value by adding $\alpha_1$. Continue in this order.

**Proposition.** Given only those two lists of one-queries, without conditioning on any other information, the sharp risk interval is

$$
\left[
D=\max_{0\le x<H}\left(\sum_{i\le x}\alpha_i-\sum_{t<x}\beta_t\right),
\quad\min(1,M)
\right].
$$

Each difference under the maximum is the chance a qualifying run covers $x$ or ends at $x-1$. There cannot be two such runs in the same string, since consecutive maximal one-runs have at least one zero between them. The upper bound follows by counting. If singleton or other measurements are available too, this is still a valid outer bound but need no longer be sharp.

**Sharpness.** Start with any compatible full distribution. Retain the expected count of each long run interval and drop all short runs. Think of each long run $[i,t-1]$ as a job that occupies slots $i,\ldots,t$, including the mandatory gap right after the run. Slot $H$ can be included at the right boundary. The total load at $x$ is the expression in the maximum. At $H$ the load is no greater than at $H-1$. Assign the jobs in order of start time to a continuous pool of labels $[0,D)$, using a distinct subset of labels of the required measure wherever jobs overlap. This is possible greedily. At each start all conflicting previous jobs cover that slot and have mutually disjoint labels there. Their load plus the arriving mass is at most $D$. Ties at a common start can be processed sequentially. Every label records pairwise separated runs and hence a valid string, with zeros elsewhere. Empty strings can fill labels $[D,1]$. At a slot attaining the maximum, every label below $D$ is used. Uniform labels yield probability $D$ of a hit. For the upper endpoint, whenever a positive measure of labels has at least two jobs and another set of positive measure is empty, move a job from multiple-job labels to empty ones, splitting weights as needed. This preserves all job masses and increases the fraction with an event. Formally split finitely many path types into weighted single-job strings until either all $M$ units of mass are separate or the total nonempty mass is 1. This preserves all $\alpha,\beta$, proving both endpoints.

The standard interval scheduling argument is equivalent to fractional coloring of an interval graph. It gives a strong comparator for any proposed use of the larger path-flow problem. The expression for $D$ dominates the maximum window probability and the maximum mass of starts in any block of $k+1$ positions. When $D=\min(1,M)$ no further data can change either endpoint. At risk threshold $\tau$ with action at equality, $D\ge\tau$ or $M<\tau$ already certifies a decision under all full extensions.

## Adaptive restriction with the full table as reference

If $M=0$, both endpoints vanish. Otherwise put $E=\min\{t:\beta_t>0\}$ and $L=\max\{i:\alpha_i>0\}$. No successful run finishes before $E-1$, and no successful run starts later than $L$. If $E\ge L$, two hits cannot coexist, so both endpoints equal $M$. Otherwise request the following second-round information, in addition to the known singleton and first-round information.

- Zero-queries of length at least two inside $[E-1,L]$.
- One-queries of length at least two and less than $k$ inside $[E,L-1]$.

To prove sufficiency, remove the marked arcs and make each marked head a supply of its original mass and each tail a demand of the same mass, as in the [independent derivation](../../review/e3/README.md). Each path with $m$ hits has $m-1$ unmarked segments between successive hits when $m\ge1$ and one last segment from the final hit to the terminal. The lower endpoint is $M$ minus the maximum possible mass in such links. The upper endpoint is the maximum mass escaping from hits to the far terminal via unmarked arcs. These are ordinary capacitated flows. For either chosen subflow subtract its capacities from the unmarked flow including its supplies and demands. Decompose the residual and glue back the original marked arcs at their endpoints to recover a feasible full path law. Acyclicity ensures this is possible, splitting weights as necessary.

Only zero-run start nodes $t=E,\ldots,L-1$ and one-run start nodes $t=E+1,\ldots,L$ can mediate between successive hits. A successful link starts at a zero-run node at or after $E$ and terminates at a one-run node at or before $L$. Other unmarked exits from this active region can only escape and never return. They can accept their full original weights by thinning the corresponding original suffixes. Every active internal unmarked arc has mass given by the four-term difference on exactly the listed moments. For a zero-run the largest required interval extends from $E-1$ to $L$. For a short one-run the four-term formula can use lengths up to $k+1$ and no endpoints outside $[E,L-1]$. At a node with bit $b$ and start $t$ the remaining escape mass is

$$
P(X_{t-1}=1-b,X_t=b)-
{\bf1}\{b=1\}\alpha_t-\sum_{\text{internal safe arcs out}}f.
$$

The first term needs only singletons and the adjacent table. All supplies at $t\ge L$ escape immediately. Hence the two sharp endpoints can be calculated using this smaller graph and exactly these queries. This proof includes deterministic or sparse tables. For a fixed policy independent of the first round, use $E=k,L=H-k$ to recover the earlier worst-case list.

## Accounting and assumptions

Single-step probabilities that equal zero or one can reduce the requests further. A known contrary bit forces the answer to zero. Strip endpoints known to be the requested bit. If one unknown bit remains, the answer is already available. If more remain, query the resulting canonical interval, reusing duplicate responses. This trimming depends only on the free singletons. A mask delivers both extrema, counted once even when both are read. The two rounds count only batches of nonsingleton queries and assume the free singleton vector has already been supplied. All requests within each round can be made in parallel.

The [integer implementation](weather_flow.cc) compares exact member counts for all masks, the minimum fixed set, the two-round policy, and both variants with trimming. Its oracle records unique masks and restricts adaptive inference to singleton and requested measurements. In [direct path tests](test_weather.py) separate LPs over all binary strings also validate the cheap interval using **only** the two listed lengths. The simulations report mask counts rather than assuming a speedup for any particular provider.

