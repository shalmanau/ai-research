# Which interval queries determine the sharp risk of a sustained breach?

This is a candidate theorem and proof for internal review. The underlying disjunctive maximum-flow formula is **prior work**. It is Theorem 1 (OR-Quant) of [Ma, Zheng and Kingsford, 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC8892959/), DOI [10.1089/cmb.2021.0444](https://doi.org/10.1089/cmb.2021.0444). We found the precise match after deriving an equivalent pair of flow computations during E1. We study which measurements are needed to instantiate these computations for runs in a binary sequence.

The short-horizon identity for $H\le 2k$ is [Eryılmaz (2009), as reproduced by Salehi (2016), Eq. 2.3](https://dml.cz/bitstream/handle/10338.dmlcz/145891/AplMat_61-2016-5_3.pdf). See [scope and prior art](../../literature/run_review.md).

## Observation model

Take any joint law of $X_0,\ldots,X_{H-1}$ in $\{0,1\}^H$. For example, $X_t=1$ when a real process strictly exceeds a fixed tolerance $u$. For each contiguous interval let

$$
q^b_{i,j}=P(X_i=\cdots=X_j=b),\qquad 0\le i\le j<H.
$$

In the example these are the CDF of the maximum at $u$ for $b=0$ and the strict upper tail of the minimum at $u$ for $b=1$. Fix $2\le k\le H$. Let $B_k$ denote the existence of at least $k$ consecutive ones. Given any subset of the measurements, the sharp interval is the minimum and maximum of $P(B_k)$ over every joint law agreeing with the measurements. The domain of the theorem consists of feasible data. No assumptions of stationarity, Markov dependence, independence, continuity or joint consistency across different $u$ enter the argument.

**Theorem.** Suppose singleton probabilities are given. Count the two adjacent queries as equivalent, since
$q^0_{i,i+1}=1-P(X_i=1)-P(X_{i+1}=1)+q^1_{i,i+1}$.
The following union is the unique smallest fixed subset of the remaining scalar queries that preserves the sharp interval from all contiguous measurements for every feasible input, up to this equivalence.

1. All one-queries of lengths $k$ and $k+1$ that fit.
2. If $H>2k$, every zero-query of length at least two inside $[k-1,H-k]$.
3. If $H>2k$, every one-query of length at least two and less than $k$ inside $[k,H-k-1]$.

In fact for each retained nonsingleton query there are two feasible full vectors differing only there, modulo the adjacent equivalence, with some endpoint differing by at least $1/3$. Thus if a device returns both answers for each interval, the union of the retained masks is also a smallest fixed set of masks.

For $H=16$ and $k=4$ the full table needs 120 nonsingleton masks. The theorem needs 57, with 76 scalar answers after removing redundant information. For $H=96$ and $k=48$ the numbers of masks are 4,560 and 97. These are counts of measurements. A model's runtime may also include a shared encoder or batching overhead.

## Reduction to path flows

Write $q=0$ outside the horizon. Let $f^b_{i,j}$ be the chance of a maximal constant $b$-run that starts at $i$ and ends at $j$, including runs touching an endpoint. By inclusion and exclusion,

$$
f^b_{i,j}=q^b_{i,j}-q^b_{i-1,j}-q^b_{i,j+1}+q^b_{i-1,j+1}.
$$

Inversion sums $f$ over all containing intervals of the same bit. Put a node $(i,b)$ at the start of each possible run. Draw an arc for each run to $(j+1,1-b)$ with capacity $f^b_{i,j}$. Identify the two time-zero nodes as the source, preserving the bit on each arc. Identify both destinations at time $H$ as the sink. A realized string traverses a unique path and every such path defines a string. Consequently a feasible table gives a nonnegative unit flow by taking expectations. Conversely a nonnegative unit flow decomposes into weighted paths, which recover the table by inversion. All compatible laws are exactly these path decompositions. This is a feasibility criterion for the complete table.

Mark the arcs with $b=1$ and $j-i+1\ge k$. By OR-Quant the lower endpoint is one minus the largest source-to-sink flow after deleting all marked arcs. The upper endpoint is the largest flow from the source to a new sink obtained by redirecting every marked arc to it, retaining all other arcs and discarding the old sink as a terminal. To see the lower formula, extract a maximum unmarked subflow and decompose the residual. Any residual unmarked path would improve the subflow. For the upper formula, truncate every hit path at its first mark. Conversely, move the terminal arcs of a feasible truncated flow back to their original destinations. After subtraction from the unit flow, the acyclic residual has supplies at the original source and the destinations of truncated paths, and its only demand is at the original sink. Decomposition from these supplies completes all truncated paths up to their prescribed weights, splitting weights as needed. This also covers marks already ending at the sink. No path law can have more hit mass than the maximum truncated value.

## Sufficiency

If $H\le 2k$ there cannot be two distinct maximal runs of length at least $k$. The event probability equals their expected count,

$$
\sum_{j-i+1=k}q^1_{i,j}-\sum_{j-i+1=k+1}q^1_{i,j}.
$$

Indeed each one-run of length $r\ge k$ contributes $r-k+1$ and $r-k$ respectively. This proves the short-horizon case.

Let $H>2k$. A path arriving at node $(t,b)$ can have a past mark only if $t\ge k+b$. A path leaving this node can have a future mark only if $t\le H-k-1+b$. The offsets account for the zero required to separate runs. Contract the early nodes $t<k+b$ to the source and the late nodes $t>H-k-1+b$ to the old sink. The two sets are disjoint. Both contractions preserve the two flow values. The early region has no incoming edges from outside and contains no internal mark. Its entire outward unit flow, with the original capacities, is distributable using its original internal flows. Every componentwise smaller outward demand is routable by decomposing that unit flow up to its exits and thinning each exit separately. The late region has no outgoing edges to the outside and no internal mark, so the reverse argument holds for incoming demands. In the upper computation late arrivals on unmarked arcs are discarded. Exit or entry arcs that are themselves marked retain this label. Merge parallel arcs of the same label, discard internal loops, and redirect marks for the upper computation.

Each interval coordinate $q^b_{i,j}$ with $j-i+1\ge 3$ affects at most four run capacities. These form a two-by-two array on tails $(i,b),(i+1,b)$ and heads $(j,1-b),(j+1,1-b)$, with alternating coefficients of opposite signs. Each row and each column has sum zero. This argument concerns linear coefficients, so it does not perturb a feasible distribution through infeasible intermediate points.

- For $b=1$ and length at least $k+2$, all four arcs are marked. The lower network deletes them. The upper network identifies their destinations, so row-wise cancellation removes the coordinate.
- For $b=0$, or for $b=1$ and length less than $k$, all four arcs are safe. If $i<k+b-1$ both tails contract to the source. If $j>H-k-b$ both heads contract to the old sink. In either case all coefficients cancel. Within these two contracted regions internal edges can simply be dropped.
- For an adjacent pair when $k>2$, varying $q^1_{i,i+1}$ varies $q^0_{i,i+1}$ by the same amount. For each bit, the affected safe arcs are $[i,i+1]$ with sign $+$, and $[i,i]$, $[i+1,i+1]$ with sign $-$. If $i<k-1$, both tails are early, the two edges ending at $i+1$ cancel and $[i,i]$ is internal. If $i+1>H-k$, both heads are late, the two edges starting at $i$ cancel and $[i+1,i+1]$ is internal. When $k=2$ all adjacent pairs are retained by rule 1.

Only the listed coordinates and singletons remain. Hence two full feasible extensions of the smaller table have the same endpoints. The set of laws agreeing with the smaller table is the union of all their feasible full extensions, so its endpoints are the same too. The sparse operator in [minimal.py](minimal.py) collects the coefficients directly, without inventing a feasible completion for omitted coordinates.

## Necessity

In the first three constructions take two fair bits $X,Y$ at the tested endpoints $i,j$. Compare $Y=X$ to $Y=1-X$. Set all unmentioned positions to zero. Only measurements covering both variable regions could change. Nonadjacent witnesses change exactly one coordinate. Adjacent witnesses also change its equivalent query. In each construction the constraints fix the stated risk for every compatible law unless specified otherwise.

**Lengths $k$ and $k+1$ of ones.** Place ones in the strict interior. For length $k$ the event is $X=Y=1$ and for length $k+1$ it is $X=1$ or $Y=1$. External zeros prevent extension. If $k=2$ and the length is two, place $1-X$ immediately to the left when possible and $1-Y$ immediately to the right when possible. The deterministic disagreement at each present outer boundary follows from the adjacent tables and ensures that only the tested pair can trigger the event. In all cases the risk gap is $1/2$.

**Central zero intervals of length at least three.** Fill the strict interior with zeros. Place $k-1$ ones immediately outside each endpoint. The only possible hit is $X=1$ or $Y=1$. Longer zero intervals spanning both endpoints are blocked on the outside and all-one intervals are blocked inside. The risk gap is $1/2$.

**Short central one intervals, including interior adjacent pairs for $k>2$.** Fill the strict interior with ones. Put $k$ copies of $1-X$ immediately to the left and $k$ copies of $1-Y$ immediately to the right. The adjacent tables force equality within each outer block and disagreement at its inner boundary. The middle length is less than $k$, so a hit occurs exactly when $X=0$ or $Y=0$. Each interval crossing one of the inner boundaries has zero mass of either constant bit. The gap is $1/2$.

**Boundary adjacent pairs when $H>2k$, $k>2$.** Consider $i=k-1,j=k$. Use the following three strings with equal weights. Append zeros on the right as needed. Exponents denote repetition.

| Law A | Law B |
|---|---|
| $1^{k-1}00 1^k$ | $1^{k-1}01 0^k$ |
| $0^{k-1}11 0^k$ | $0^{k-1}10 1^k$ |
| $1^k0 0^k$ | $1^k0 0^k$ |

The first two rows have a forced change immediately outside the tested pair on both sides. All queries except that pair coincide. In both tables only the first and last displayed length-$k$ blocks can trigger, each with chance $1/3$. In A every last-block hit has a zero at $j$, since the pair at $j,j+1$ cannot both be one. Also $P(X_j=0,X_{j+1}=1)=1/3$. It follows that this pair event is exactly the last-block hit up to null sets. In A the queried pair is 00 with probability $1/3$ and the corresponding 000 triple starting at $i$ has probability zero. Therefore every last-block hit has a zero at $i$, ruling out a first-block hit. Both endpoints in A are $2/3$. In B the last two rows can exchange suffixes after their shared zero at $j$, where both have a zero-run beginning at $j$. Swapping whole continuations there preserves maximal-run frequencies while concentrating both hits on one row. The lower endpoint in B is $1/3$. Reversing the strings covers the right boundary. This finishes the proof.

## Software checks and scope

The test suite [test_minimal.py](test_minimal.py) compares both endpoints to two separate all-path linear programs, with the retained and the complete measurements, for three empirical laws at every $(H,k)$ through $H=10$. It constructs all 3,469 required-coordinate witnesses through $H=18$, checks the measurement differences and the gap, and checks their full endpoints by the direct path LP through $H=8$. It also verifies symbolic cancellation through $H=36$. These tests are separate from an independent review.

The theorem concerns a fixed set of contiguous queries and exact feasible probabilities at a single threshold. It does not assert optimality for adaptive queries, arbitrary noncontiguous masks, a distribution-specific criterion, a particular finite-precision model, inconsistent forecasts, or intervals that have statistical confidence coverage. If a repair computes retained moments from unretained ones, omitting raw inputs may change that repair. The cost of this distinction must be measured.

