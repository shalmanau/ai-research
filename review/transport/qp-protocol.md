# Quadratic phase validation

Register before any numerical phase result for RMS. This tests the local dual formula in rms-envelope.md. It does not involve T2, T3 or any model evaluation.

For periodic phase midpoints $t_j=(j+1/2)/N$ take arbitrary distributions of integer offsets $k=-2,\ldots,3$ with masses $w_{jk}$. Use the same cyclic derivative equation as in validation-protocol.md. Minimize the sum over phase cells of $\sum_k w_{jk}|k-t_j|/2+\beta p_j^2$, divided by $N$. The independent coefficient program maximizes $\sum_j[\min(a_j t_j,(1-a_j)(1-t_j))-(N(a_{j+1}-a_j))^2/(4\beta)]/N$ over $a_j\in[0,1]$. Neither program imposes the phase profile or predicted contact structure. Both problems are convex quadratic programs. Use Clarabel with one CPU and double precision.

Test $N=128,512,1024$ and $\beta=.25,1,3,5.9,6,6.1,10,40,128,1000$. Report both objective values, their difference, feasibility, deviation from equation (1) in rms-envelope.md, mass outside adjacent knots, measured squared movement and its analytic limit. Investigate solver infeasibility or duality errors above $10^{-6}$ and formula error above $(1+\beta)/N^2+10^{-6}$. The latter is a diagnostic tolerance. Do not silently drop warnings or rare outliers.
