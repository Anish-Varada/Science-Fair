# Why density can shift toward the center

All rates and variances below use one trading day as the time unit. Returns are natural log ratios in decimal units. The models describe adjusted prices under the historical distribution.

## From prices to returns

With constant price drift $b$ and volatility $s_G>0$, geometric Brownian motion solves

$$
dS_t=bS_t\,dt+s_G S_t\,dW_t.
$$

Itô’s formula gives $d\log S_t=(b-s_G^2/2)\,dt+s_G\,dW_t$. Integrating for one day gives $R=m_G+s_G Z$ with $m_G=b-s_G^2/2$ and $Z$ standard normal. The Gaussian log likelihood for $n$ returns is

$$
\ell_G=-\frac n2\log(2\pi s_G^2)-\frac{1}{2s_G^2}\sum_i(r_i-m_G)^2.
$$

Setting the two derivatives to zero gives $\hat m_G=\bar r$ and $\hat s_G^2=n^{-1}\sum_i(r_i-\bar r)^2$. A tenfold increase in a deviation multiplies its weight in this sum by 100.

In Merton’s model a jump multiplies the price by $e^{Y_j}$. Write the price as

$$
S_t=S_0\exp\left(mt+\sigma W_t+\sum_{j=1}^{N_t}Y_j\right).
$$

Here $m$ is the continuous log drift. $N_t$ is a Poisson process with rate $\lambda$, and the $Y_j$ are independent normal log jumps with mean $\mu_J$ and variance $\tau^2$. The jump sizes, count process and Brownian motion are independent. Taking the one-day log ratio gives

$$
R=m+\sigma Z+\sum_{j=1}^K Y_j,\qquad K\sim\mathrm{Poisson}(\lambda).
$$

The latent jump count cannot be read off an observed return. Even a no-jump day can exceed a threshold.

## Mixture and variance

Independent normals add their means and variances. Given $K=k$ the mean is $a_k=m+k\mu_J$ and the variance is $v_k=\sigma^2+k\tau^2$. Writing $\phi(r;a,v)$ for a normal **density with variance** $v$, total probability gives

$$
f_M(r)=\sum_{k=0}^{\infty} w_k\phi(r;a_k,v_k),\qquad
w_k=e^{-\lambda}\lambda^k/k!.
$$

The mixture is summed before taking the logarithm. Since the Poisson mean and variance both equal $\lambda$,

$$
\begin{aligned}
E[R]&=m+\lambda\mu_J,\\
\operatorname{Var}(R)
&=E[\operatorname{Var}(R\mid K)]+\operatorname{Var}(E[R\mid K])\\
&=\sigma^2+\lambda\tau^2+\lambda\mu_J^2.
\end{aligned}
$$

At fixed total variance, a positive jump contribution requires a smaller Brownian variance. In the empirical fits total variances could differ. Simply adding centered jumps to an unchanged Gaussian would lower its peak.

## Proof under symmetry and equal total variance

Assume **a common zero center, zero jump mean, equal total variances** and positive $\lambda,\sigma,\tau$. Then $V=\sigma^2+K\tau^2$ has $E[V]=s_G^2$. At zero each normal component has height $1/\sqrt{2\pi V}$. Since $h(v)=v^{-1/2}$ has $h''(v)=3/(4v^{5/2})>0$ and $V$ is nonconstant, strict Jensen gives

$$
f_M(0)=\frac{E[h(V)]}{\sqrt{2\pi}}>
\frac{h(E[V])}{\sqrt{2\pi}}=f_G(0).
$$

Continuity extends this inequality to a neighborhood of zero. The comparison accounts for every component’s probability weight.

### Why four crossings occur under these assumptions

Set $x=r^2$. The density ratio becomes

$$
H(x)=\sum_k w_k\frac{s_G}{\sqrt{v_k}}
\exp\left[\frac{x}{2}\left(\frac1{s_G^2}-\frac1{v_k}\right)\right].
$$

1. The peak result gives $H(0)>1$. At least one positive-weight term has $v_k>s_G^2$, so $H(x)$ tends to infinity.
2. Both densities integrate to one. Surplus area near zero forces a deficit somewhere, so $H$ falls below one.
3. Every summand is convex in $x$ and some are strictly convex. The finite-valued sum is strictly convex. It intersects a horizontal line at most twice. By continuity the two crossings of one are necessary, and both are at positive $x$.

Each solution gives two returns $\pm\sqrt{x}$. This proves exactly four crossings **in this symmetric case**. With nonzero jump means or unmatched variances the argument no longer establishes the result. The [numerical search](methodology.md) checks the actual fits independently.

## Applying the result to the fitted curves

The proof predicts a shape under specific assumptions. For the fitted models, we locate the crossings numerically and compare them with the training percentiles. The link to the experiment is the log density ratio. At a crossing it equals zero. On either side its sign tells us which curve is higher.

For an observation $r_t$, define $d_t=\log f_M(r_t)-\log f_G(r_t)$. A curve twice as high earns $\log 2$ more. For each region $A$ with count $n_A>0$,

$$
D_A=\sum_{t:r_t\in A}d_t,\qquad
\frac{D_A}{T}=\frac{n_A}{T}\frac{D_A}{n_A}.
$$

Thus both frequency and average size matter. An empty set contributes zero with undefined conditional mean.

### Size bands and fitted density regions

Let $S,B,L,X$ denote the small, intermediate, large and extreme bands of absolute returns formed from the [training percentiles](methodology.md). Write $D_j$ for the summed gain in training decile $j$ evaluated on test observations. Additivity gives

$$
D=D_S+D_B+D_L+D_X=\sum_{j=1}^5 D_j+\sum_{j=6}^9 D_j+D_{10}.
$$

The original ordinary and exceedance totals are $D_O=D_S+D_B$ and $D_E=D_L+D_X=D_{10}$ at the 90th cutoff. Separately, the four ordered fitted crossings $c_1<c_2<0<c_3<c_4$ define a center $C$, two shoulders $I$ and far tails $F$. For the observed signs, $D_C+D_F$ is gross positive gain, and the fraction offset by shoulder losses is $-D_I/(D_C+D_F)$. The center share is $D_C/(D_C+D_F)$. Both ratios are undefined when gross gain vanishes.

Each size band splits across the three fitted regions. For example, $D_B=D_{B\cap C}+D_{B\cap I}+D_{B\cap F}$. Summing the twelve cells in either direction gives the same $D$.

**What can the fits determine by themselves?** Let $u_q$ be the training quantile of absolute returns. If $u_{0.50}<\min(-c_2,c_3)$, the whole interval $[-u_{0.50},u_{0.50}]$ lies inside the center. Every small return then has positive gain. Similarly, if

$$
\max(-c_2,c_3)<u_{0.80}<u_{0.90}<\min(-c_1,c_4),
$$

both sides of decile 9 lie in the shoulders. Every return in that decile has negative gain. These are empirical comparisons of two sets of boundaries. They do not follow from the percentile definitions. Even when the signs are fixed, the observed counts and score magnitudes determine the net result.

## Tail probabilities and the event score

Integrating the mixture over both tails gives

$$
p_M(u)=\sum_k w_k\left[\Phi\left(\frac{-u-a_k}{\sqrt{v_k}}\right)+
\Phi\left(\frac{a_k-u}{\sqrt{v_k}}\right)\right].
$$

GBM uses the single component $(m_G,s_G^2)$. A density crossing equates two heights. It places no equality constraint on these integrals. Absolute frequency error is $|p_j-n_E/T|$ for model $j$.

For the realized category $B_t\in\{O,E\}$, factor $f_j(r_t)=P_j(B_t)f_j(r_t\mid B_t)$. Taking the log ratio and summing gives

$$
D=n_E\log\frac{p_M}{p_G}+(T-n_E)\log\frac{1-p_M}{1-p_G}
+\sum_t\log\frac{f_M(r_t\mid B_t)}{f_G(r_t\mid B_t)}.
$$

The first two terms score event occurrence. The last term assesses the density of the specific returns within both categories. This identity splits each day’s score, whereas the two sample partitions above group entire days.

## Reference

R. C. Merton (1976), *Option pricing when underlying stock returns are discontinuous*, Journal of Financial Economics 3, 125–144. The empirical implementation uses the daily physical log drift convention above.
