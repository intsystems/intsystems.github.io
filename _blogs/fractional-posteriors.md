---
edit: true
title: "Variational Learning of Fractional Posteriors: Evidence Bounds and Interval Calibration"
lang: en
date: 2026-12-18
read_time: 10
authors:
  - Sergey Dementiev
summary: "A 95% credible interval need not cover the truth 95% of the time. A Gaussian mixture and a variational autoencoder show what changes when we raise the likelihood to a fractional power."
tags:
  - bmm
  - Bayesian inference
  - Variational inference
  - Calibration
cover: /images/blog/fractional-posteriors/01-coverage.png
---

## Posterior mass and interval coverage

Among the Gaussian mixture fits reported by [Chai and Bonilla](https://proceedings.mlr.press/v267/chai25a.html), the tightest lower bound on the log evidence came with the widest credible intervals. A different fit gave coverage closer to the nominal level. Why do the two criteria disagree?

Let $$q(\mu\mid D)$$ approximate the posterior of a component mean $$\mu$$ given data $$D$$, and let $$I_\alpha(D)$$ be its central credible interval of mass $$1-\alpha$$. Denote by $$\mathbb P_{\star}$$ the sampling law at fixed parameters, including the true mean $$\mu_\star$$. Posterior mass and frequentist coverage refer to different laws:

$$
\begin{gathered} \int_{I_\alpha(D)} q(\mu\mid D)\,\mathrm{d}\mu=1-\alpha, \\
\kappa(\mu_\star)=\mathbb P_{\star}\{\mu_\star\in I_\alpha(D)\}. \end{gathered} \tag{1}
$$

The first equality holds by construction for each sample. In the second, the sample varies and the interval moves with it. Calibration at $$\mu_\star$$ requires $$\kappa(\mu_\star)=1-\alpha$$, an equality that even the exact posterior need not satisfy at every fixed parameter value.

For a Gaussian marginal with mean $$m(D)$$ and standard deviation $$s(D)$$, write $$c_\alpha=\Phi^{-1}(1-\alpha/2)$$, where $$\Phi$$ is the standard normal distribution function. The interval covers $$\mu_\star$$ precisely when

$$
|m(D)-\mu_\star|\leq c_\alpha s(D). \tag{2}
$$

![A central Gaussian credible interval and the region of fitted centres and scales that cover the true mean.](/images/blog/fractional-posteriors/01-coverage.png)

*Figure 1.* Left: the shaded area is the mass of a single fitted interval. Right: the shaded region contains the pairs $$(m,s)$$ satisfying (2). Coverage is the sampling probability of this region.

In Figure 1, increasing $$s$$ can move a fit into the shaded region without changing $$m$$. A gain in coverage can therefore occur even if the bias of the estimated mean persists. Fractional inference provides a way to adjust this scale through the power of the likelihood.

## A variational bound for the original evidence

Let $$z$$ collect the unknowns, $$p(z)$$ be their prior density and $$L(z)=p(D\mid z)$$ the likelihood. A fractional posterior reduces the weight of the log likelihood relative to the log prior:

$$
\begin{gathered} p_\gamma(z\mid D)=\frac{p(z)L(z)^\gamma}{Z_\gamma}, \\
Z_\gamma=\int p(z)L(z)^\gamma\,\mathrm{d} z,\quad 0<\gamma\leq 1. \end{gathered} \tag{3}
$$

At $$\gamma=1$$ this is Bayes' rule and $$Z_1=p(D)$$ is the model evidence. Ordinary variational inference maximises the evidence lower bound (ELBO) over a tractable family of densities $$q$$. Replacing $$L$$ with $$L^\gamma$$ in the ELBO and substituting (3) into the Kullback–Leibler divergence gives

$$
\begin{gathered} \underbrace{\gamma\,\mathbb E_q[\log L]-\operatorname{KL}(q\|p)}_{\mathcal F_\gamma(q)} \\
=\log Z_\gamma-\operatorname{KL}\!\left(q\,\|\,p_\gamma(\cdot\mid D)\right), \end{gathered} \tag{4}
$$

where $$\operatorname{KL}(q\|p)=\mathbb E_q[\log(q/p)]$$. At unit power, $$\mathcal F_1=\operatorname{ELBO}$$. For general $$\gamma$$, the maximum is $$\log Z_\gamma$$, attained at $$q=p_\gamma(\cdot\mid D)$$. An increase in $$\mathcal F_\gamma(q)$$ across powers may reflect a larger normalising constant rather than a smaller approximation error.

### Hölder's inequality

Chai and Bonilla bound the same quantity $$\log p(D)$$ at every power. Let $$w=q/p$$, where $$q$$ is absolutely continuous with respect to the prior, and suppose the moments below are finite and positive. For $$0<\gamma<1$$, apply Hölder's inequality with exponents $$1/(1-\gamma)$$ and $$1/\gamma$$:

$$
\mathbb E_q[L^{1-\gamma}] =\mathbb E_p[L^{1-\gamma}w] \leq \big(\mathbb E_p[L]\big)^{1-\gamma} \big(\mathbb E_p[w^{1/\gamma}]\big)^\gamma .
$$

The first exponent cancels the power on the likelihood inside the expectation. This recovers the original evidence $$\mathbb E_p[L]=p(D)$$. Taking logarithms and rearranging yields

$$
\mathcal L_\gamma(q)= \frac{\log\mathbb E_q[L^{1-\gamma}]}{1-\gamma} -\frac{\gamma\log\mathbb E_p[w^{1/\gamma}]}{1-\gamma} \leq \log p(D). \tag{5}
$$

The second term penalises departures from the prior. Indeed, $$\mathbb E_p[w]=1$$ and the map $$u\mapsto u^{1/\gamma}$$ is strictly convex, so $$\mathbb E_p[w^{1/\gamma}]\geq 1$$, with equality only for $$q=p$$.

Hölder's inequality is tight exactly when $$w^{1/\gamma}\propto L$$, that is, when $$q=p_\gamma(\cdot\mid D)$$. Thus (4) and (5) have the same unrestricted maximiser. Within a family that excludes this density the objectives can select different approximations.

### The ELBO as a limit

For fixed $$q$$, put $$a=1-\gamma$$, $$b=1/\gamma-1$$ and $$K_X(t)=\log\mathbb E_q[\exp(tX)]$$. Since $$\mathbb E_p[w^{1/\gamma}]=\mathbb E_q[w^b]$$,

$$
\mathcal L_\gamma(q)=\frac{K_{\log L}(a)}{a}-\frac{K_{\log w}(b)}{b}.
$$

Both $$a$$ and $$b$$ tend to zero as $$\gamma\uparrow 1$$. If the moment generating functions are finite near zero, $$K_X(0)=0$$ and $$K'_X(0)=\mathbb E_q[X]$$. Thus

$$
\lim_{\gamma\uparrow 1}\mathcal L_\gamma(q) =\mathbb E_q[\log L]-\operatorname{KL}(q\|p)=\operatorname{ELBO}(q).
$$

## Uncertainty in a Gaussian mixture

Let $$c_i$$ index the component generating observation $$x_i$$. For a mixture with equal mixing weights, known observation variance $$\sigma^2$$ and independent Gaussian priors on the means, write

$$
x_i\mid c_i=k,\mu_k \sim \mathcal N(\mu_k,\sigma^2),\qquad \mu_k\sim\mathcal N(0,\tau^2).
$$

For any given assignment vector $$c$$, the conditional posterior $$p(\mu_k\mid c,D)$$ may be sharply concentrated. Its centre, however, can vary across plausible assignments. The law of total variance separates these contributions:

$$
\begin{aligned} \operatorname{Var}(\mu_k\mid D)&= \mathbb E_{c\mid D}\!\left[\operatorname{Var}(\mu_k\mid c,D)\right] \\
&\quad +\operatorname{Var}_{c\mid D}\!\left(\mathbb E[\mu_k\mid c,D]\right). \end{aligned} \tag{6}
$$

A mean-field approximation $$q(c,\mu)=\prod_i q(c_i)\prod_k q(\mu_k)$$ makes $$\mathbb E_q[\mu_k\mid c]$$ independent of $$c$$. The second term in (6) then vanishes under $$q$$. This can lead to undercoverage, but the first term also changes, so the direction of the variance error is not guaranteed.

### The conditional update

Chai and Bonilla ([Section 3.1.3](https://proceedings.mlr.press/v267/chai25a.html)) use an ordinary variational bound for the assignments and a fractional bound for the means. Fix the responsibilities $$r_{ik}=q(c_i=k)$$. In the expected complete-data log likelihood, observation $$i$$ contributes to component $$k$$ with weight $$r_{ik}$$. Applying (3) to the resulting weighted likelihood yields

$$
\log q_{\gamma,k}(\mu_k) =-\frac{\mu_k^2}{2\tau^2} -\frac{\gamma}{2\sigma^2}\sum_i r_{ik}(x_i-\mu_k)^2+\mathrm{const}.
$$

Completing the square gives $$q_{\gamma,k}=\mathcal N(m_{\gamma,k},s_{\gamma,k}^2)$$, where

$$
\begin{gathered} S_k=\sum_i r_{ik},\\ s_{\gamma,k}^{-2}=\tau^{-2}+\gamma S_k/\sigma^2,\\ m_{\gamma,k}=s_{\gamma,k}^2\,\frac{\gamma}{\sigma^2}\sum_i r_{ik}x_i . \end{gathered} \tag{7}
$$

![At fixed responsibilities the Gaussian widens as the likelihood power decreases.](/images/blog/fractional-posteriors/02-width.png)

*Figure 2.* Gaussian update at fixed responsibilities. Left: densities centred at their respective means, for unit power and for $$\gamma_0<1$$. Right: the variance in (7) as a function of the likelihood power.

For $$S_k>0$$, reducing $$\gamma$$ decreases the precision supplied by the sample and leaves the prior precision unchanged. The interval widens while its centre moves towards the prior mean. In a full refit the responsibilities change as well, so Figure 2 alone cannot predict the resulting coverage.

## Selecting the power by calibration

Let $$I_{\gamma,k}^{(r)}$$ be the interval for mean $$\mu_k^\star$$ fitted to the $$r$$-th sample from the same mixture. Comparing a component across fits requires consistent labels. For $$R$$ replications, the empirical coverage and mean length are

$$
\begin{gathered} \widehat\kappa_k(\gamma)=\frac{1}{R}\sum_{r=1}^R \mathbf{1}\{\mu_k^\star\in I_{\gamma,k}^{(r)}\}, \\
\overline\ell_k(\gamma)=\frac{1}{R}\sum_{r=1}^R \big|I_{\gamma,k}^{(r)}\big|. \end{gathered} \tag{8}
$$

To separate the effects of location and scale, the authors kept the centres from ordinary variational inference and substituted the variances from fractional fits. The resulting intervals had nearly the same coverage as the full fractional fits. Thus the change in width accounts for most of the observed gain in this experiment.

The authors fitted a separate regression line for each component, with observed coverage $$\widehat\kappa_k(\gamma)$$ as the predictor and trial power $$\gamma$$ as the response. They evaluated the lines at $$1-\alpha$$ and refitted the mixture at the average of the predicted powers.

![The fitted power gives nearly 95% coverage for the second mixture component, with longer intervals than at unit power.](/images/blog/fractional-posteriors/03-calibration.png)

*Figure 3.* Coverage and mean length for the second component ([Table 1](https://proceedings.mlr.press/v267/chai25a.html)). Circles mark fixed powers, diamonds the fitted power, and the dashed line the nominal coverage.

The fitted power brings coverage closer to the target at the cost of longer intervals (Figure 3). This procedure needs the true means. The authors chose and assessed $$\gamma$$ on the same simulations, so the evaluation is not independent.

### Why tightness does not imply calibration

The smallest power in Figure 3 yields the tightest reported bound despite overcoverage. For the general bound (5), every power attains $$\log p(D)$$ if the family contains all $$p_\gamma$$. Even a family containing only the prior can make the gap arbitrarily small, since

$$
\mathcal L_\gamma(p) =\frac{\log\mathbb E_p[L^{1-\gamma}]}{1-\gamma} \longrightarrow \log p(D) \qquad (\gamma\downarrow 0). \tag{9}
$$

For finite positive evidence, $$L^{1-\gamma}\leq 1+L$$ justifies the limit by dominated convergence. Here $$q$$ uses no information from the sample, however tight the bound becomes.

## Comparing bounds with a fixed decoder

In a variational autoencoder, the encoder approximates the posterior of a latent code $$z$$ given an image $$x$$. Only the decoder $$p_\theta(x\mid z)$$ and the prior enter the evidence:

$$
\log p_\theta(x)=\log\int p_\theta(x\mid z)\,p(z)\,\mathrm{d} z.
$$

Retraining the decoder changes this quantity. A higher bound could then reflect a better generative model rather than a smaller gap to the evidence.

On MNIST, Chai and Bonilla froze the decoder and prior, then trained a fresh Gaussian encoder $$q_\gamma(z\mid x)$$ for each power. They scored each encoder on the same test images using both its training objective and the ordinary ELBO.

![On MNIST, lowering the training power raises the fractional bound but lowers the ordinary ELBO for the same decoder.](/images/blog/fractional-posteriors/04-mnist.png)

*Figure 4.* MNIST test estimates ([Table 7](https://proceedings.mlr.press/v267/chai25a.html)). Each segment joins the fractional bound (circle) and the ELBO (square) for one encoder. The markers overlap at unit power.

As the power decreases, the estimated fractional bound rises while the ordinary ELBO falls (Figure 4). To interpret the latter trend, evaluate (4) at unit power using the encoder trained at $$\gamma$$:

$$
\log p_\theta(x)-\operatorname{ELBO}(q_\gamma) =\operatorname{KL}\!\left(q_\gamma(z\mid x)\,\|\,p_\theta(z\mid x)\right). \tag{10}
$$

For each image, $$\log p_\theta(x)$$ is common to all encoders. The drop in the mean ELBO therefore estimates an increase in the mean KL divergence to the ordinary posterior. The authors report a single run, so variation across training runs is unknown.

The power $$\gamma$$ determines which density makes (5) exact. Neither the sampling law in (1) nor the Bayesian posterior in (10) depends on it. For the mixture, the relevant comparison is interval length at the desired coverage. For the encoders, it is the ordinary ELBO under a common decoder.

## References

- K. M. A. Chai and E. V. Bonilla. [Variational Learning of Fractional Posteriors](https://proceedings.mlr.press/v267/chai25a.html). *Proceedings of ICML*, PMLR 267, pp. 7058–7088, 2025.
- S. Dementiev. [Bayesian Multimodeling seminar slides on fractional posteriors](https://github.com/intsystems/BMM/blob/main-26-27/student_talks/sem_1/BMM_26_Dementiev_Fractional_Posteriors.pdf), 2026 (in Russian).
