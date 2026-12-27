# Quantizing run probabilities for all contiguous forecast periods

Fix one binary event definition and run duration $k$ at a time. We observe only $w,v$ as defined in [the band analysis](bands.md). We study the information provider's problem of *choosing* the release, separately from the consumer's problem of interpreting independently rounded numbers. We do not assume calibrated forecasts. We do require a feasible input law.

## What any subperiod can identify

Use start indices $0\le a\le b<n=H-k+1$ to denote the period $[a,b+k-1]$. Write $A_i,B_i$ for the cumulative start and finish counts in expectation and $B_j=0$ at negative indices. Even conditioning on **the entire** pair of arrays $w,v$, the sharp probability interval for an event in this period is
$$
L_{ab}=\max_{a\le i\le b}\{A_i-B_{\max(a-1,i-k-1)}\},
\qquad U_{ab}=\min(1,A_b-B_{a-1}).
$$
All columns on the right can be found from windows wholly in the period. Thus additional windows outside the period do not shrink either endpoint. Feasible sets of probabilities for *several events simultaneously* are not asserted to be products of these intervals.

**Proof.** Match starts and finishes as in [the band analysis](bands.md). A maximal run of ones $[s,t+k-1]$ is represented by a job $[s,t+k]$ including the separator slot. The job qualifies for this event when $s\le b$ and $t\ge a$. Since $s\le t$, the qualifying mass is $A_b-B_{a-1}$. Its maximum simultaneous load occurs between $a$ and $b$, and there the load is $A_i-B_{\max(a-1,i-k-1)}$. Coloring only these jobs gives both displayed endpoints. If $b-a\le k$, all qualifying jobs overlap at $b$ and the endpoints already coincide. An existing full law gives this unique answer.

Otherwise an earlier omitted job ends no later than $a-1+k$, and a later one starts no earlier than $b+1$. The two groups cannot conflict with each other. Extend any coloring of the qualifying jobs by coloring the earlier jobs in descending order of end, and the later jobs in ascending order of start. All already colored jobs conflicting with a new earlier job cover its last slot. The corresponding slot for a new later job is its first. Total load on any slot is at most one. This proves extension for either coloring, with discrete colors when all masses are integer multiples of the member weight. Truncating to $[a,b]$ in the start-index sequence replaces the first start mass by $w_a$ and the final finish mass by $w_b$, so the expressions use only internal inputs.

A prefix pass followed by a sliding maximum gives constant-time queries after standard range-maximum preprocessing. In particular put $d_i=A_i-B_{i-k-1}$. Then
$$
L_{ab}=\max\{A_{\min(b,a+k)}-B_{a-1},\ \max_{a+k<i\le b} d_i\}.
$$
The second term can be dropped on an empty range. For a single period the cost is linear without preprocessing.

## Minimax loss at a fixed display precision

Release $w',v'$ induced by an arbitrary set of $R$ equal-weight strings, with repetitions allowed. The strings need not be original ensemble members. The receiver decodes all sharp endpoints by the same formulas. Define the loss as the maximum absolute difference between the original and released entries, over $w,v$ and every subperiod's two endpoints. Take the best release separately for each input law, then the worst such law. For $R\ge2$ and every $k$, this minimax loss is exactly
$$
\boxed{(1-1/(2n))/R}.
$$

In the rest of the proof scale every quantity by $R$, so the load constraint is $R$ and all encoded potentials must be integers. There are $2n$ relevant potentials, $0,A_0,\dots,A_{n-1},B_0,\dots,B_{n-2}$, since $B_{n-1}=A_{n-1}$. Apply a shared shift $u\in[0,1)$ and replace every $x$ by $\lfloor x+u\rfloor$. Every inequality $x-y\le m$ with integer $m$ is preserved. The release is feasible by the integer characterization. The change to **any** difference of potentials has absolute value less than one. Maxima and clipping preserve this bound, so it holds for both endpoints. A uniform random shift gives unbiased entries and unbiased *unclipped* differences. Maxima and clipping need not be unbiased.

For the optimal universal constant, place the fractional parts on a circle of circumference one. Cut the circle in a largest open gap between successive values, of length $g\ge1/(2n)$. Choose the shift so the cut is at the discontinuity of rounding. All residual fractional parts then lie in an interval of length $1-g$. Their differences are exactly the errors on differences of potentials, proving the upper bound. This is a special case of [Doerr's basic totally unimodular matrix bound](https://doi.org/10.37236/1526), applied to $2n-1$ nonconstant columns and rows consisting of potential differences. The short shared-shift proof is included to specify an encoder. We claim no new general discrepancy inequality.

**Matching example.** Put $\delta=1/(2n)$, $w_i=1+\delta$ and $v_i=1-\delta$ in scaled units. The total $M=2-\delta\le R$ and the table is feasible by the band characterization. If every entry error were strictly smaller than $1-\delta$, all released $w,v$ would equal 1. This gives released total 1, so the error on the full upper endpoint is $1-\delta$, a contradiction. The witness also covers $n=1$. The scope $R\ge2$ matters when using this example.

## Endpoint-only loss

If we omit raw entry errors from the loss, $w_i$ still matters because it is the answer for a single window. The minimax constant times $R$ becomes
$$
c_n=
\begin{cases}
1/2 & n=1,\\
2/3 & n=2,\\
1-1/(2n-2) & n\ge3 .
\end{cases}
$$

For $n=1$, round the sole probability to nearest. For $n=2$ the requested values are $w_0,w_1,M$ with $0\le w_i\le M\le\min(R,w_0+w_1)$. Choose the largest allowed integer for each $w_i$ within $2/3$ of it, and initially the smallest allowed integer for $M$ within $2/3$ (all choices in $[0,R]$). Each chosen $w_i$ is strictly greater than $w_i-1/3$. Thus their integer sum is at least $\lceil M-2/3\rceil$. Clamp each rounded $w_i$ from above to the chosen $M$, preserving both feasibility and the error bound. Equality is forced by $w_0=w_1=1/3,\ M=2/3$.

For $n\ge3$ remove two leaves of the difference graph, $A_0$ and $B_{n-2}$. Apply the largest-gap procedure to the remaining $2n-2$ potentials. Denote outputs by primes. Round $A_0$ to its nearest integer in $[B'_0,A'_1]$. This changes it by at most $c_n$ because both boundary errors relative to zero are bounded by $c_n$. Round the final width $w_{n-1}$ to its nearest integer in
$$
[A'_{n-1}-A'_{n-2},\ A'_{n-1}-B'_{n-3}]
$$
and recover $B'_{n-2}$ by subtraction. Each boundary of this interval is a difference of two core potentials, so the width error is again at most $c_n$. These choices preserve all constraints. In particular $A'_0\le A'_1\le R$ and $B_{n-2}$ enters no load constraint as $k\ge1$. The two removed potentials contribute to endpoint formulas only via $w_0$ and $w_{n-1}$.

For the converse, set $\delta=1/(2n-2)$ and use
$$
A_i=1+(2i-1)\delta\quad(1\le i<n),\qquad
B_{i-1}=2i\delta\quad(1\le i\le n-2).
$$
Complete with $A_0=B_0$, $B_{n-2}=B_{n-3}$ and $B_{n-1}=A_{n-1}$. This is feasible since the total is $2-\delta\le R$. Follow the closed walk
$$
0,\ A_1,\ B_0,\ A_2,\ B_1,\ \ldots,\ A_{n-2},\ B_{n-3},\ A_{n-1},\ 0 .
$$
Each forward increase is a subperiod upper endpoint $1+\delta$, and each intermediate decrease is a one-window endpoint $1-\delta$. Error strictly smaller than $1-\delta$ would force each to be 1. Clipping cannot hide a larger difference on these edges since $R\ge2$. The walk forces $A'_{n-1}=1$, contradicting the full upper endpoint $2-\delta$.

## Interpretation and limits

The worst-case amplification from independent point errors can grow linearly in the horizon. Structured release avoids that growth for this particular information interface. No claim follows for arbitrary thresholds, simultaneous durations, or a request for the *actual* member event rate rather than its identification interval. An application with access to full trajectories and a single specified event can simply ask for that event directly. The relevant comparison is an interface for many subperiods, including its per-query cost, access to raw data, bit cost and alternative encoders. Feasibility of a release never implies statistical calibration.

