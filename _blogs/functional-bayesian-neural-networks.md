---
edit: true
title: What should a Bayesian neural network be uncertain about?
lang: en
date: '2026-12-13'
read_time: 7
authors:
- Georgii Chirkov
summary: A visual introduction to functional variational Bayesian neural networks,
  from stochastic process priors and functional ELBO to finite measurement sets and
  empirical results.
tags:
- bmm
- Bayesian methods
- Deep Learning
- Gaussian processes
cover: /images/blog/functional-bayesian-neural-networks/cubic-regression.png
---

A neural network represents a function. A Bayesian neural network represents a distribution over functions. Yet a common way to train one is to put a distribution over its weights and hope that the resulting predictions express meaningful uncertainty.

What if we worked with functions directly? In 2019, Sun, Zhang, Shi and Grosse proposed this idea in [Functional Variational Bayesian Neural Networks](https://arxiv.org/abs/1903.05779). Their method uses a neural network as a computational tool while performing inference in function space.

## A problem with the weights

Swap two hidden neurons and rearrange their corresponding connections. The parameter vector changes, but the function does not. This makes it difficult to express beliefs about smoothness or periodicity through a weight prior. It also helps explain why a posterior over weights can be complicated, while Bayes by Backprop (BBB) often approximates it with independent Gaussians.

![Cubic regression for BBB and fBNN across network depths.](/images/blog/functional-bayesian-neural-networks/cubic-regression.png)

*Figure 1. Original paper, Fig. 1 (p. 2). Cubic regression, 20 observations (red). Blue curves and bands show predictive means and standard deviations. Columns: one, two, three and five hidden layers, each with 100 units.*

Look at the top row. As the network grows deeper, the BBB predictions change dramatically, and the five-layer model even struggles to fit the observations. The larger functional models (bottom row) are much more consistent, though the smallest is not expressive enough.

In this example, increasing network depth makes approximate inference in weight space more difficult. The functional approach keeps the prior over functions fixed as the architecture changes. The approximation can grow without redefining the inference target.

## What do we actually want to learn?

Imagine forecasting temperature. We expect a smooth trajectory and perhaps a daily cycle. These are beliefs about functions, not weights. A stochastic process lets us describe them directly. With a Gaussian process (GP), the kernel specifies how function values at different inputs are related.

![Samples from smooth RBF and periodic Gaussian process priors.](/images/blog/functional-bayesian-neural-networks/gp-priors.png)

*Figure 2. Illustrative samples from zero-mean, unit-variance GPs with an RBF kernel (left) and a periodic kernel (right). Each line is one sampled function; the right-hand curves repeat every 2.5 input units. Not results from the paper.*

Exact GP regression typically costs cubic time in the number of observations. Neural networks support mini-batch training. Can we use a GP to express our beliefs and a network to approximate the resulting posterior?

A prior need not be Gaussian. A program that samples random change points and segment slopes also defines a stochastic process, even if its marginal densities are hard to evaluate.

## A neural network as a generator of functions

Let a stochastic network take an input $x$ and a random vector $\xi$. Fix $\xi$ and evaluate the network at multiple inputs to get one function. Resample $\xi$ to get another.

$$f(x)=g_\phi(x,\xi),\qquad \xi\sim p(\xi).$$

Sharing the same $\xi$ across all inputs gives a coherent function sample, rather than independent noise at each prediction. This captures uncertainty about the underlying function (epistemic uncertainty). Observation noise belongs in the likelihood.

## The same ELBO, a different space

In weight-space variational inference, the evidence lower bound (ELBO) balances fitting the data and staying close to the weight prior:

$$\mathcal L_{\mathrm{weight}}=\mathbb E_{q(w)}[\log p(\mathcal D\mid w)]-\mathrm{KL}(q(w)\Vert p(w)).$$

The functional ELBO keeps the same logic, but p and q now denote stochastic processes:

$$\mathcal L(q)=\mathbb E_q[\log p(\mathcal D\mid f)]-\mathrm{KL}(q\Vert p).$$

The prior p describes plausible functions before observing data. The network induces q, which we train to approximate the posterior. The regularizer now compares distributions of functions, not their parameter vectors.

## Looking at functions through a finite window

Two random function generators can have identical distributions at each individual input yet disagree on how their values move together. For example, take two bivariate normal distributions with standard normal marginals and opposite correlations.

![Bivariate normal samples with correlations +0.85 and -0.85.](/images/blog/functional-bayesian-neural-networks/joint-distributions.png)

*Figure 3. Synthetic samples of $(f(x_1), f(x_2))$ under two bivariate Gaussians. Both coordinates have $\mathcal N(0,1)$ marginals in both models, while their joint dependence differs.*

For a finite set $X$, write $f_X$ for the vector of function values and $P_X,Q_X$ for its distributions under two processes. Theorem 1 of the paper states:

$$\mathrm{KL}(P\Vert Q)=\sup_{X\text{ finite}}\mathrm{KL}(P_X\Vert Q_X).$$

All finite joint distributions together characterize the process. A single set of points need not recover the full KL. Restricting the set gives a finite-dimensional approximation to the functional ELBO:

$$\mathcal L_X(q)=\mathbb E_q[\log p(\mathcal D\mid f)]-\mathrm{KL}(q(f_X)\Vert p(f_X)).$$

## Where should we look?

Searching for the points of largest disagreement creates a GAN-like minimax game. But the authors found that it tends to concentrate on observed regions. Instead, they sample a mini-batch of training inputs and extra locations from the domain of interest.

![Labelled mini-batch inputs and additional unlabelled measurement points.](/images/blog/functional-bayesian-neural-networks/measurement-set.png)

*Figure 4. Synthetic measurement set. Blue dots: labelled mini-batch inputs. Orange crosses: additional, unlabelled inputs. Only the blue inputs enter the likelihood; the KL compares the joint distribution on both sets.*

Extra points do not supply observations or force a reduction in uncertainty. They give the prior a way to influence predictions away from the data. If X contains all training inputs, Theorem 2 gives a genuine lower bound:

$$\mathcal L_X(q)=\log p(\mathcal D)-\mathrm{KL}(q(f_X)\Vert p(f_X\mid\mathcal D)).$$

With a smaller set, the finite objective is not in general a lower bound on the full-data evidence.

## How do we actually train it?

We can sample the network output $z=f_X$, but its density is usually intractable. Using reparameterization, the gradient of the KL reduces to a backpropagated difference of score functions: $\nabla_z\log q_\phi(z)$ and $\nabla_z\log p(z)$. The spectral Stein gradient estimator (SSGE) estimates scores from samples. For a GP prior, the score can be calculated analytically.

At each step, draw a labelled mini-batch $B$ and extra inputs $M$, sample functions on $X=B_x\cup M$, and update $\phi$ using the likelihood and estimated KL gradients. The practical objective is (Eq. 12):

$$\frac{1}{|B|}\sum_{(x,y)\in B}\mathbb E_q[\log p(y\mid f(x))]-\lambda\,\mathrm{KL}(q(f_X)\Vert p(f_X)).$$

The authors use $\lambda=1/\lvert B\rvert$ rather than $1/N$ ($N$ is the dataset size), strengthening regularization because the finite KL underestimates the full KL. The network can still use independent Gaussian weights because the functional objective changes the loss rather than requiring a different architecture.

## Does it work beyond toy examples?

For atmospheric CO₂ at Mauna Loa, BBB and fBNN use the same architecture and seasonal input feature. The functional model uses a structured GP prior.

![Mauna Loa CO₂ forecasts from BBB, fBNN and GP.](/images/blog/functional-bayesian-neural-networks/co2-forecast.png)

*Figure 5. Original paper, Fig. 4 (p. 19). Observations (red) cover 1958–2003; the authors forecast 2004–2048. Blue curves and bands represent predictive means and standard deviations.*

The fBNN forecast resembles the GP more closely. This is a qualitative extrapolation comparison, not validation against future observations. In contextual bandits, the authors also report relatively stable fBNN performance as networks grow, unlike BBB. The regression results are competitive, but not uniformly better.

## What the method does not solve

The full functional KL can be infinite. Finite measurement sets and score estimation introduce approximation error, and the choice of measurement distribution matters. The network may not capture the full posterior diversity, as the paper observes for implicit piecewise priors.

## Conclusion

Functional variational inference expresses prior beliefs directly over functions and uses a neural network to approximate the posterior. The experiments show promising behaviour as networks grow, although results depend on the prior, measurement points and quality of the approximation. Choosing plausible functions is a useful starting point for building a Bayesian model.

Original figures: Sun, Zhang, Shi & Grosse, ICLR 2019, [arXiv:1903.05779v1](https://arxiv.org/abs/1903.05779v1).
