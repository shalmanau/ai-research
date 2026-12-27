# T3. A finite-bit quantizer with a rank coupling

The probability law here is specified by a discrete program with a rounded standard Gaussian source. The program can contain clipping, ties and noninvertible updates. Its **analysis** uses two invertible maps on real inputs.

## Integer rank permutation

Fix $L=65536$. At a quantizer with binary32 input $v$ and step $\Delta>0$, set
$$
z=\mathrm{fl}_{32}(v/\Delta),\qquad g=\lfloor Lz+1/2\rfloor.
$$
The second operation rounds halfway ties toward positive infinity, implemented in binary64 on the bounded ratios here. Choose $d$ uniformly from the $L$ odd numbers $1-L,\ldots,L-1$. Code and reconstruct as
$$
m=\left\lfloor\frac{2g+d+L}{2L}\right\rfloor,\quad
m_c=\operatorname{clip}(m,-127,127),\quad
\widehat v=\Delta(m_c-d/(2L)).
$$
The last expression describes the intended affine reconstruction. The numerical implementation dequantizes after matrix products. This is a grid version of subtractive dither with one additional rounding of the normalized signal. Code $m$ can never be at a tie in this definition.

To couple this computation to a smooth proxy, instead draw $j$ uniformly from $0,\ldots,L-1$. Put
$$
m=\lfloor(g+j)/L\rfloor,\qquad d=(2m+1)L-2(g+j)-1.
$$
For each $g$ the map $j\mapsto d$ is a permutation onto the required odd numbers because $(g+j)\bmod L$ visits every residue. Moreover $2g+d+L=2(m+1)L-2j-1$ gives the same $m$ under the original quantizer. Hence using independent ranks everywhere reproduces the specified program's law, even under feedback, by successive conditioning on the latent and earlier codes. The permutation depends on $v$, and therefore on the latent. For fixed $j$, the **unclipped** ideal reconstruction is
$$
\Delta(g/L+e_j),\qquad e_j=(j+1/2)/L-1/2 .
$$
No continuous auxiliary random bits are needed. The natural smooth proxy replaces this by $v+\Delta e_j$, drops clipping and uses real arithmetic. The shift $e_j$ remains fixed in that proxy's inversion. A real network with the original fixed offsets $d$ would generally have a different derivative.

For a signed int8 matrix $C$ and binary32 column scale $\gamma$, compute two signed int32 products $m_c C$ and $d C$, using effective scale $\beta=\mathrm{fl}_{32}(\Delta\gamma)$. Compute $(m_c C)\beta + [b- (d C)\beta/(2L)]$ with integer accumulators cast to binary32 before scaling and each subsequent operation rounded to binary32. Use H8r's stored biases, tanh, rounded residual additions and reporting convention. Width at most 64 keeps the second product within $64\cdot65535\cdot127<2^{31}$. A shared table of shifts would let the bias correction be precomputed. This saves one matrix product per reuse at the cost of dependence among multiple generated records. There is no speed claim for independent draws.

## Direct evaluation on discrete reports

Let $F$ denote the entire finite reporting program for the teacher. Call $G_j$ the entire reported student with rank table $j$. For any fixed rank table, let $W_j$ be the invertible proxy above. We use the T2 network with real quantized weights, shifts on the same caps and no clipping. Each residual branch is contractive independently of the shifts. Let $T$ be the real teacher. For each discrete report $B$, use representative $c_B$ and map
$$
M_{B,j}(x)=W_j^{-1}\big[c_B+\alpha(T(x)-c_B)\big],\qquad
J_{B,j}(x)=\alpha^d\frac{|\det DT(x)|}{|\det DW_j(M_{B,j}(x))|}.
$$
Here $d$ in the exponent denotes the latent dimension, $\alpha>0$ is fixed, and each map is a diffeomorphism. For $X\sim p$, $B=F(X)$, $Z=M_{B,j}(X)$ define $A$ as the exact test $G_j(Z)=B$. With $Q$ the law of $F(X)$ and $S$ that of $G_j(X)$ under independent ranks,
$$
\boxed{D_\lambda(Q,S)\le
E_{X,j}\left[1-\mathbf1_A\min\left(1,\frac{p(Z)J_{B,j}(X)}{\lambda p(X)}\right)\right].}
$$
This extends the deterministic H8r injection to a finite rank representation. For fixed $B,j$, the accepted mass in the subtracted term is bounded by $Q_B$ directly. By change of variable under $M_{B,j}$ it is also bounded by $P(G_j(X)=B)/\lambda$. Average these two bounds separately over $j$, then sum $\min(Q_B,S_B/\lambda)$ over reports. The proof does not need the numerical teacher or student to be close to the proxies. A poor proxy yields few accepted preimages. It cannot invalidate the inequality. The construction certifies one-record marginal laws and independent discrete shifts.

Our estimates approximate these real integrals by Monte Carlo and the proxy inversion by floating-point iteration. Inversion residuals, sensitivity to near ties and a uniform contraction certificate are diagnostic. Full certification of each last bit would require validated numerics. Statistical intervals do not include numerical uncertainty.
