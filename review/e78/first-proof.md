# Blind review of E7/E8

Input limited to the lab director's statement in /workspace/lab/ops/e78_blind.md. No project implementation or peer solution consulted. The following proof was written before computing any brute-force comparisons. Assume n≥1, k≥1 and R≥1.

## The table is one Catalan object

Define M_ab=1{A_b−B_{a−1}≥τ} for 0≤a≤b<n. It is an upper set under interval inclusion and M_ab=0 is exactly the no-action label. By the supplied lower endpoint, the must-act label means that **some contained** [c,d] with d−c≤k has M_cd=1. Indeed, the candidate ending at d in that maximum starts at max(a,d−k), and any shorter contained positive candidate implies that one by inclusion. All other positives are unresolved. Thus the ternary table and M determine each other.

Encode M by e_a, the first positive right endpoint in row a or n if absent. Then a≤e_a≤n and e is nondecreasing. All such sequences occur. Set A_i=τ+ε(i−e_0), B_{a−1}=ε(e_a−e_0) for 1≤a<n and B_{n−1}=A_{n−1}. Taking 0<ε<min(τ,1−τ)/(n+1) gives A_i≥0 and A_i≤1, and B_i≤A_i follows from A_i−B_i=τ+ε(i−e_{i+1})>0 for i<n−1. The threshold is attained precisely for b≥e_a. This works even for tiny or near-one τ.

Reversing e and subtracting from n yields a nondecreasing sequence of length n with entry i at most i+1, indexed from zero. Prefixing a zero gives the usual x-coordinates before the north steps of a Dyck path of semilength n+1. There are Catalan(n+1)=choose(2n+2,n+1)/(n+2) possibilities, hence the exact minimum is ceil(log₂ Catalan(n+1)) fixed bits. Lexicographic ranking or any Dyck path rank attains it.

## Linear-time criterion for one empirical table

For counts, use x_a=B_{a−1}, a=0,…,n−1, and y_b=A_b−T. Let

    r_b = #{a:e_a≤b},      q_b=max(0,b−k),     p_b=min(b+1,n−1).

The positive rows in column b are precisely 0,…,r_b−1. They require y_b≥x_{r_b−1} when r_b>0. The negatives require y_b≤x_{r_b}−1 when r_b≤b. All x,y are integral and nondecreasing, x_0=0. Feasibility additionally requires x_{p_b}−T≤y_b≤x_{q_b}+R−T. For the last column the lower bound is exactly the constraint B_{n−2}≤A_{n−1}, and one sets B_{n−1}=A_{n−1}.

Each time 1≤r_b≤b we need a strict x increment at index r_b. Let d_j be its indicator, counted only once for each j. Equivalently

    d_j = 1{e_j > max(j,e_{j−1})},     1≤j<n.

This equivalence follows by taking b=max(j,e_{j−1}) at the first opportunity for a separating column. The smallest possible gaps arise from x_0=0, x_j=∑_{i=1}^j d_i. Every feasible vector has at least these increments.

Use this minimal x to check the following bounds for every b.

    x_{p_b} − x_{r_b} ≤ T−1               whenever r_b≤b
    x_{r_b−1} − x_{q_b} ≤ R−T             whenever r_b>0
    x_{p_b} − x_{q_b} ≤ R                 always.

They are necessary by combining the lower and upper bounds on y_b. Every positive difference on the left can only increase if one enlarges the x increments. A negative difference is harmless since all right sides are nonnegative. They are sufficient too. Choose y_b as the maximum of x_{p_b}−T and x_{r_b−1} when the latter exists. Both lower bounds are nondecreasing, and all upper bounds hold by the three checks and the definition of d. Recover A_b=T+y_b and B_i=x_{i+1} except for the required terminal equality. This also constructs new valid w,v from the supplied relations. A single forward pointer gives the r_b from e in O(n) time. Reading an explicit full table and checking its consistency takes O(n²).

The same procedure answers whether one may remap T for this one table. Set a_* to the maximum first left side, b_* to the maximum positive part of the second, c_* to the maximum third, taking empty maxima as zero. Exactly the integers in [a_*+1,R−b_*] work provided R≥c_*.

## Universal empirical budgets

Write h=floor(n/2), g=max(0,min(k,n−1)−1). Universality holds exactly when

    T≥h+1   and   R−T≥g.

For the first inequality, at fixed b with r_b≤b all e_j for j≥r_b lie in [b+1,n]. Thus strict rises in e from r_b through p_b are at most min(b+1,n−b−1)≤h. For n≥2 attain h with e_j=min(n,h+j) and b=h−1. Then r_b=0 and the next h steps all have d=1. The n=1 bound is vacuous beyond T≥1.

For the second, d_j=1 with j≤r_b−1 implies j<e_j≤b. There are at most max(0,b−1−q_b)≤g such j after q_b. At b=n−1, take e_j=min(j+1,n−1) to attain g. The maximum third left side is at most min(k+1,n−1), automatically bounded by h+1+g. Both necessary witnesses may differ, which suffices for a **common** T.

For a fixed τ, T=ceil(Rτ). The exact least R is

    max(1, floor(h/τ)+1, ceil(g/(1−τ))).

With a common remapped cutoff, the least R is h+1+g, and every T in [h+1,R−g] works.

A separate interpretation would allow choosing a different cutoff for each encoded table, with a way of communicating that choice. One must then maximize max(c_*,a_*+1+b_*) over tables. The two individual extremizers above need not coexist. I will check this case independently.

## Small simplification

The third check is redundant even for a single table. For each column with 0<r_b≤b split x_{p_b}−x_{q_b} at x_{r_b} and x_{r_b−1}. The three resulting contributions are bounded by a_*, 1 and b_*. For r_b=0 the first check alone covers the difference. For r_b=b+1 the second check plus one possible strict rise suffices. Thus R_min(e)=a_*+1+b_* exactly when the cutoff is free. The companion codec.py uses only those first two bounds and a reflection-principle Dyck ranking implementation.
