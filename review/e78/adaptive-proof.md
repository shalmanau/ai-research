# A distinct remapping convention

This extension was derived by hand after first-proof.md, still before brute force or peer review. Suppose each table may select and convey its **own** count cutoff T. Let K=min(k,n−1), h=floor(n/2). The exact least R that covers all tables is

    1 + max(h, K, floor((n+K−2)/2)).

This allows a different T for each table. The budget of communicating that choice is separate.

Proof. Retain the notation of first-proof.md. The minimum for one table is max(c_*,1+a_*+b_*), and c_*≤K+1. We need the maximum of a_*+b_*. Fix columns t,s attaining a=a_* and b=b_* respectively. With positive a,b, the relevant sets of indices where d_j=1 are

    P = {j:r_t<j≤p_t},             Q = {j:q_s<j≤r_s−1},

where both sets are intersected with {j:d_j=1}. Their sizes are a,b. Points (j,e_j) over these strict rises have both coordinates strictly increasing. Every P point has j≤t+1 and e_j≥t+2 since e_{j−1}>t. Number the P points from 1 to a. For point i, j≤t+1−a+i and e_j≥t+1+i, so e_j−j≥a. For every Q point number i, j≥max(0,s−k)+i and e_j≤s−b+i, giving e_j−j≤K−b.

If a+b≤K we are done. Otherwise P and Q cannot overlap. Each set is a contiguous block in the same list of strict rises. If P precedes Q, its largest e_j is at least 2a and there are b later strict rises with e_j≤n−1. Hence 2a+b≤n−1. If Q precedes P, its last index j is at most r_t. If e_j>t then e_j−j≥t+1−r_t≥a, impossible for Q. Thus e_j≤t. The first P index must then be at least j+2, because its predecessor has e>t. The last P index is at least a+b+1 and its e is at least 2a+b+1≤n. Again 2a+b≤n−1. In either case b≤K−1 gives a+b≤floor((n+K−2)/2). If b=0, a≤h. If a=0, b≤K.

The h witness is in first-proof.md. For n≥2, e_j=j+1 throughout gives a=1 and b=K−1, attaining K. The third term is needed only for K≥2 and u=floor((n−K)/2)≥1. Put e_j=j+1 for j<K, e_j=min(n,j+u) thereafter. At column s=K, the first K−1 strict rises are counted in Q, so b≥K−1. At column t=K+u−1, r_t=K, with u strict rises from K+1 through K+u counted in P. Thus a+b≥K−1+u=floor((n+K−2)/2). This proves all bounds including n=1 by direct inspection.
