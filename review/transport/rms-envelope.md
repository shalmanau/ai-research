# The exact frontier for squared error and Wasserstein-2

This extends [per-teacher.md](per-teacher.md) to a displacement measured by RMS. A squared-error budget changes the transition law. Simply replacing the mean length by an RMS bound in the earlier formula is valid but generally loses sharpness.

## Statement

Adopt the assumptions and notation of per-teacher.md, including the branch weight condition $B\epsilon_B\to0$, and require finite second moments of $X,T(X)$. Write $r(y)=\|\nabla u(y)\|$ and $d\nu=q(y)dy/(Cu(y))$. Use one of the following costs, matching the indicated positive weight.

| Cost $d_B^2$ | Weight $w(y)$ |
|---|---|
| $\mathbb E\|S_I X-TX\|^2$ or $W_2^2(s_B,q)$ | $u(y)r(y)^2$ |
| $\mathbb E|u(S_I X)-u(TX)|^2$ or $W_2^2(u_\#s_B,u_\#q)$ | $u(y)$ |

For $\limsup B^4d_B^2/C\le H$, the sharp lower bound for $\liminf B\,\mathrm{TV}(s_B,q)/C$ is
$$
\boxed{\Psi_2(H)=\sup_{\lambda\ge0}\left\{\int F_2(\lambda/w(y))\,d\nu(y)-\lambda H\right\}},
$$
where
$$
c(\beta)=\begin{cases}
1/2,&0\le\beta\le6,\\
(3/(4\beta))^{1/3},&\beta>6,
\end{cases}
\qquad
F_2(\beta)=\begin{cases}
1/8+\beta/720,&0\le\beta\le6,\\
1/6-3c(\beta)^2/10+c(\beta)^3/3,&\beta>6.
\end{cases} \tag{1}
$$
Each teacher satisfying the assumptions admits a sequence of finite uniform-seed piecewise translations attaining the bound. There is no bound here on the number of translation pieces. For normalized RMS relative to $\sqrt{\mathbb E\|TX\|^2}$, multiply the squared relative error by $\mathbb E\|TX\|^2$ before forming $H$. This is an asymptotic statement and is not a finite-network certificate.

## A phase identity

On a period $[0,1]$ set $t$ to be the phase, $c=c(\beta)$, $P_c(t)=-\tfrac12\min(t,1-t,c)^2$ as before, and use **mean** centering
$$
d(c)=c^2/2-2c^3/3,\quad
\psi_c(t)=P_c(t)+d(c),\quad
M_2(c)=\int\psi_c^2=\frac{4c^5}{15}-\frac{4c^6}9.
$$
The micro-scale upper-rounding fraction is $\mu=t+\psi_c'$, zero for $t<c$, equal to $t$ in the middle and one for $t>1-c$. The TV cost $V(c)=1/6-c^2/2+2c^3/3$ is unchanged. For $\beta>0$ define a periodic coefficient by
$$
A(0)=1/2,\qquad A'(t)=2\beta\psi_c(t).
$$
The zero integral of $\psi_c$ and its reflection symmetry imply $A(1-t)=1-A(t)$ and $A(1/2)=1/2$. On $[0,c]$,
$$
A(t)=1/2+2\beta d(c)t-\beta t^3/3.
$$
For $\beta\le6$ the slope at $1/2$ is $-\beta/6\ge-1$ and the slope is nonincreasing on $[0,1/2]$. Thus $1/2\le A(t)\le1-t$ there. For $\beta>6$ the slope on $[c,1/2]$ equals $-1$ exactly and $A(t)=1-t$ on this segment. The first segment again lies between $1/2$ and $1-t$. Hence $0\le A\le1$ and throughout the period
$$
g(A,t)=A(t-\mu)+\mu(1-t),\qquad
g(a,t)=\min(at,(1-a)(1-t)).
$$
Integration by parts and $A'=2\beta\psi_c$ give
$$
\int_0^1\left[g(A,t)-\frac{A'(t)^2}{4\beta}\right]dt
=V(c)+\beta M_2(c)=F_2(\beta). \tag{2}
$$
Indeed, the term beyond $V(c)$ in $\int g$ is $-\int(A-1/2)\psi_c'=\int A'\psi_c$. For any other periodic coefficient valued in $[0,1]$, using the same $\mu$ gives an upper bound on $g$ since the minimum is over all fractions. Completing the square pointwise in its derivative shows (2) is optimal. Substitution yields (1). In particular $F_2'(\beta)=M_2(c(\beta))$, including $\beta=6$ by agreement of the two one-sided derivatives. The derivative at zero is understood from the right.

## From finite inequality to the quadratic lower bound

Use the T1 finite inequality before bounding the coefficient difference, as in per-teacher.md. For ordinary length take a smooth coefficient of the form $a_B(y)=A(y,Bu(y))$ with periodic second argument, in $[0,1]$, equal to $1/2$ outside a fixed compact subset of $\Omega$. Its first spatial derivative is $B A_t\nabla u+O(1)$ and its Hessian is $O(B^2)$ uniformly. The smooth approximations below are fixed before $B$ tends to infinity. Couple $Y\sim q$ to $Y'\sim s_B$ with the prescribed same-input cost or with an optimal Wasserstein coupling. For $\lambda>0$, Taylor's formula and the vector Young inequality give
$$
\frac B C\,\mathbb E[a_B(Y')-a_B(Y)]\ge
-\lambda\,B^4d_B^2/C
-\frac{\mathbb E\|\nabla a_B(Y)\|^2}{4\lambda C B^2}
-O(B^3d_B^2).
$$
The last term vanishes under the budget. The weight penalty $B\epsilon_B/C$ vanishes separately. The branch weight is always computed at the actual branch input, independently of the coupling used for the coefficient term. By periodic averaging as in per-teacher.md, the lower limit is therefore bounded below by
$$
\int\!\!\int_0^1\left[g(A(y,t),t)-\frac{w(y)}{4\lambda}|A_t(y,t)|^2\right]dt\,d\nu(y)-\lambda H,\qquad w=ur^2. \tag{3}
$$
For the volume cost, work instead on the scalar variable $z=u(y)$, which has a density and lies in $[m,M]$. Use $A(z,Bz)$ as coefficient and Taylor expand in the **scalar** $z$. This gives the identical expression with $w=z$, for both same-input and Wasserstein costs.

To pass to the maximizing profiles in (2), on a compact regular region $w$ is bounded above and below by positive constants. The phase coefficient and its first phase derivative depend continuously and uniformly on $\beta=\lambda/w$ there. Approximate them by using finitely many constant $\beta$ values on disjoint compact subsets of high measure, and smooth cutoffs equal to one on the subsets with arbitrarily small extra measure on the transition regions. Outside use $1/2$, blending by convex combinations. Smooth the phase by periodic convolution with a nonnegative mollifier, preserving the value range and approximating in $C^1$ in phase. The approximation of (3) follows by boundedness on that compact. Then exhaust the regular region. The omitted integrand at $1/2$ integrates to $1/8$ per unit of $\nu$, and the target phase optimum is between $1/8$ and $1/6$. For volume use the same approximation on the compact scalar interval. At $\lambda=0$ the constant coefficient suffices. This proves the claimed lower bound.

## Attainment

Use the perturbation $Z_B$ in per-teacher.md with the present $\psi_c$. The proof there needs only a Lipschitz periodic profile. For fixed patches, the squared costs have scaled limits
$$
\lim \frac{B^4}{C}d_B^2=\sum_j\int \chi_j(y)^2 M_2(c_j)\,d\nu(y)/w(y)
$$
when computed for the same-input construction. This follows by squaring the two first-order movement expansions in per-teacher.md. The TV cost remains (5) there. In the fixed-$B$ realization lemma require convergence in mean square by using the integrable tail bound $2(\|X\|^2+\|\widetilde T(X)\|^2)$ on omitted inputs. For prescribed $B$, choose the squared-cost discrepancy below $B^{-6}$ before the diagonal limit.

If $H=0$, use the unperturbed construction. If $H\ge H_0=\int (720w)^{-1}d\nu$ and $H_0$ is finite, take $c=1/2$ throughout and use the minimum mean-centered movement. The result is $1/8$. In all other cases $0<H<H_0$ and some finite $\lambda>0$ satisfies
$$
\int M_2(c(\lambda/w))\,d\nu/w=H.
$$
Indeed this expression is continuous on positive $\lambda$, tends to $H_0$ at zero by monotone convergence, and to zero at infinity. For domination on a compact positive $\lambda$ range use boundedness of $\beta F_2'(\beta)$ for $\beta\ge0$, noting that $F_2'(\beta)=O(\beta^{-5/3})$ at infinity. Choose $c(y)=c(\lambda/w(y))$. Then (2) implies $\int V(c)\,d\nu=\int F_2(\lambda/w)d\nu-\lambda H$. Exhaust with finite patches as in per-teacher.md, using that $M_2/w$ for the selected profile is integrable. The cutoffs and their squares differ only on transitions of vanishing weighted mass. The same-input costs bound the Wasserstein costs from above. Together with the lower bound this proves equality for all four budgets.

## Why the first-order derivative penalty is valid here

At the critical scale the mean-square displacement is $O(B^{-4})$. A phase coefficient varying on spatial scale $B^{-1}$ has a Hessian of order $B^2$. Multiplying its Taylor remainder by the TV scale $B$ still leaves $O(B^{-1})$. This is why a local quadratic penalty can be justified without uniformly small individual errors or a formal interchange of derivative and limit. The regularizations of the coefficients must be fixed before taking this limit.
