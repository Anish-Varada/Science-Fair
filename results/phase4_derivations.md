# Merton tail sensitivities and attribution of log-likelihood changes

The two questions use different scores. A tail probability integrates density over a region. A daily log-likelihood evaluates density at one observed return. We derive both, then separate the effect of changing the probability of a region from the effect of changing the distribution inside it.

## 1. Condition on the number of jumps

Let $r=m+\sigma Z+\sum_{i=1}^{K}Y_i$, with independent $Z\sim N(0,1)$, $K\sim\mathrm{Poisson}(\lambda)$ and iid $Y_i\sim N(\mu_J,\sigma_J^2)$. The parameter order is $\theta=(m,\sigma,\lambda,\mu_J,\sigma_J)$. Returns and scales use decimals. The rate is expected jumps per trading day.

Conditional on $K=k$, independent normal terms add to give $r\mid K=k\sim N(a_k,v_k)$, where

$$
w_k=e^{-\lambda}\frac{\lambda^k}{k!},\qquad
a_k=m+k\mu_J,\qquad v_k=\sigma^2+k\sigma_J^2,\qquad s_k=\sqrt{v_k}.
$$

For $u\geq0$, write $z_{Lk}=(-u-a_k)/s_k$ and $z_{Rk}=(a_k-u)/s_k$. Let $\Phi$ and $\varphi$ denote the standard normal CDF and density. Symmetry gives $1-\Phi((u-a_k)/s_k)=\Phi(z_{Rk})$. Thus the two disjoint tails have conditional probability $q_k=\Phi(z_{Lk})+\Phi(z_{Rk})$. Averaging over the jump count gives

$$
\boxed{T(u;\theta)=P(|r|>u)=\sum_{k=0}^{\infty}w_k
\left[\Phi\left(\frac{-u-a_k}{s_k}\right)+\Phi\left(\frac{a_k-u}{s_k}\right)\right].}
$$

Evaluating both terms as CDFs avoids subtracting a number close to one from one.

## 2. Differentiate the tail probability

At fixed $u$, the derivatives of the two arguments with respect to the mean are $-1/s_k$ and $1/s_k$. Each argument $z$ has variance derivative $-z/(2v_k)$. Since $\Phi'=\varphi$, set

$$
A_k=\frac{\partial q_k}{\partial a_k}
=\frac{\varphi(z_{Rk})-\varphi(z_{Lk})}{s_k},
\qquad
B_k=2\frac{\partial q_k}{\partial v_k}
=-\frac{z_{Lk}\varphi(z_{Lk})+z_{Rk}\varphi(z_{Rk})}{v_k}.
$$

The differentials $da_k=dm+k\,d\mu_J$ and $dv_k=2\sigma\,d\sigma+2k\sigma_J\,d\sigma_J$ give four derivatives. For the rate, differentiate $w_k$ to obtain $w'_k=w_{k-1}-w_k$ with $w_{-1}=0$. Shifting the summation index gives $\sum_k w'_kq_k=\sum_k w_k(q_{k+1}-q_k)$. This also gives the right derivative at zero.

$$
\boxed{\begin{aligned}
\partial_m T &= \sum_{k\ge0} w_k A_k,\\
\partial_\sigma T &= \sigma\sum_{k\ge0} w_k B_k,\\
\partial_\lambda T &= \sum_{k\ge0} w_k(q_{k+1}-q_k),\\
\partial_{\mu_J} T &= \sum_{k\ge0} k w_k A_k,\\
\partial_{\sigma_J} T &= \sigma_J\sum_{k\ge0} k w_k B_k .
\end{aligned}}
$$

Termwise differentiation holds locally for positive scales and rate. On a compact neighborhood with $\sigma$ bounded away from zero, $\varphi(z)$ and $z\varphi(z)$ are bounded. The differentiated summands are bounded by a constant times $(1+k)\lambda_{\max}^k/k!$, a summable series. The shifted formula handles the rate boundary separately.

### Local change versus full change

Let $d=\theta_{\rm new}-\theta_{\rm old}$ and $\theta(s)=\theta_{\rm old}+sd$. The observed parameter step puts all five effects in the same probability units. For $g(s)=T(u;\theta(s))$, the chain rule gives $g'(s)=\nabla T(u;\theta(s))^\top d$. Hence

$$
\Delta T_{\rm linear}=g'(0),\qquad
\Delta T_{\rm exact}=g(1)-g(0)=\int_0^1 g'(s)\,ds.
$$

The signed remainder is $\Delta T_{\rm exact}-\Delta T_{\rm linear}=\int_0^1(1-s)g''(s)\,ds$, where $g''(s)=d^\top\nabla^2T(u;\theta(s))d$. A steep change in sensitivity or offsetting terms can reverse the predicted sign. For a fraction $h$ of the update, the first-order estimate is $hg'(0)$ and the local remainder is $O(h^2)$.

[Table 5](phase4_sensitivity.csv) reports **estimate minus exact** as the signed error. The gradient and parameter differences use raw coordinates. The linear and integrated contributions, errors and probability changes use percentage points, with one probability unit equal to 100 percentage points. The integrated contribution for parameter $j$ is $100d_j\int_0^1\partial_jT(u;\theta(s))\,ds$.

## 3. Differentiate the log density

For an observed $r$, let $b_k=r-a_k$ and write the log of the weighted Gaussian density as

$$
h_k=\log w_k-\tfrac12\left[\log(2\pi v_k)+b_k^2/v_k\right],\qquad
\ell=\log f(r;\theta)=\log\sum_{k\ge0}e^{h_k}.
$$

Differentiation gives $\partial_j\ell=\sum_k\pi_k\partial_jh_k$, with $\pi_k=\exp(h_k-\ell)$. These normalized weights are the conditional probabilities of each jump count given $r$. Compute $\ell$ by log-sum-exp.

The component derivatives are $\partial_{a_k}h_k=b_k/v_k$, $\partial_{v_k}h_k=(b_k^2/v_k-1)/(2v_k)$ and $\partial_\lambda h_k=k/\lambda-1$. Let $D_k=b_k/v_k$ and $H_k=(b_k^2/v_k-1)/v_k$. For the positive rates on the fitted paths,

$$
\boxed{\nabla_\theta\ell(r;\theta)=\sum_{k\ge0}\pi_k
\begin{pmatrix}
D_k\\
\sigma H_k\\
k/\lambda-1\\
kD_k\\
k\sigma_J H_k
\end{pmatrix}.}
$$

The optimization code uses log coordinates for the two scales and rate. Its summed scores therefore multiply the corresponding raw derivatives by $\sigma,\lambda,\sigma_J$. The straight path here uses raw parameters throughout.

## 4. Attribute the finite update

For each return, apply the fundamental theorem of calculus to $\ell(r;\theta(s))$.

$$
\Delta\ell(r)=\int_0^1\sum_j d_j\partial_j\ell(r;\theta(s))\,ds
=\sum_j C_j(r),\qquad
C_j(r)=d_j\int_0^1\partial_j\ell(r;\theta(s))\,ds.
$$

All five coordinates move together. Every point on the segment satisfies the scale and rate bounds because both endpoints satisfy the stricter of the two sets of bounds. The total is fixed by the endpoints. Individual contributions can depend on the path and parameterization.

For the 2020–23 absolute-return 90th percentile $u$, set $E=\{t:|r_t|>u\}$ and $O=E^c$. For group $G$, [Table 7](phase4_attribution.csv) sums $C_j$ over $G$ and divides by $n_G$ for the daily mean. [Table 6](phase4_likelihood.csv) uses the directly evaluated differences. With $\bar\delta_G$ the group mean, the overall score obeys

$$
\boxed{\Delta L=n_O\bar\delta_O+n_E\bar\delta_E
=n(\mathrm{NLL}_{\rm old}-\mathrm{NLL}_{\rm new}).}
$$

When $\bar\delta_O>0>\bar\delta_E$, the score improves precisely when $n_O\bar\delta_O>n_E|\bar\delta_E|$. The group sizes matter as much as the per-day scores.

### Separating event frequency from the sizes of returns

Let $p_E=T(u;\theta)$ and $p_O=1-p_E$. Within $G$, $f(r;\theta)=p_G f(r\mid G;\theta)$. Taking logs and summing within the group gives a second, path-independent identity.

$$
\boxed{\Delta L_G=
n_G\log\frac{p_{G,\rm new}}{p_{G,\rm old}}
+\sum_{t\in G}\log\frac{f(r_t\mid G;\theta_{\rm new})}
{f(r_t\mid G;\theta_{\rm old})}.}
$$

The first term scores the change in group probability. The second scores where density lies **within** that group, including direction and magnitude. Lowering an overestimated tail probability can improve the frequency estimate while reducing the first term for every extreme observation. Conditional density gains can offset that loss. Table 6 reports both terms.

## 5. Numerical checks

The [implementation](../phase4.py) reuses Phase 3 estimates and the original mixture functions. The Poisson truncation rule bounds omitted mass by $10^{-14}$. This bound alone does not control relative density error far into a tail.

- Direct endpoint scores use the original log density. For the likelihood integral, a single upper jump count selected at the larger endpoint rate satisfies the same omitted-mass bound throughout the path. This avoids discontinuities from changing the count during integration.
- Gauss–Legendre nodes and weights on $[-1,1]$ become $(x_i+1)/2$ and $w_i/2$. The calculation uses 64 nodes, checks each component against 32 nodes and compares with a separate 101-term calculation. No residual is redistributed.
- The [tests](../tests/test_phase4.py) compare each analytic gradient with centered differences $[F(\theta+h_je_j)-F(\theta-h_je_j)]/(2h_j)$, using $h=10^{-5}(\sigma,\sigma,\lambda,\sigma_J,\sigma_J)$. They check all eight endpoint fits, all three cutoffs and every 2026 observation. The tests also reverse the path and check the zero-rate tail limit.

[Findings and measured errors](phase4_findings.md) · [Per-day reconstruction](phase4_daily.csv)
