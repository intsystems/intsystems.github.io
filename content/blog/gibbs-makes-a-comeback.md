---
title: "Gibbs Makes a Comeback"
lang: en
date: 2026-12-13
read_time: 8
authors:
  - Maksim Ivanov
summary: "The method shows how caching intermediate computations changes the cost of a Gibbs step."
tags:
  - bmm
  - Bayesian inference
  - MCMC
cover: /images/blog/gibbs-makes-a-comeback/gibbs-overview.png
---

How often do you use Bayesian regression in practice? Imagine a table of measurements: a few dozen samples and thousands of features. You want to understand how confident a classifier is in its predictions. Standard logistic regression gives you a single set of coefficients. Bayesian regression lets you explore many plausible sets and see how the predictions change.

Unfortunately, that flexibility comes at a cost. To explore the distribution of coefficients, you need to draw samples from it. With thousands of parameters, your choice of algorithm can determine whether you get a result anytime soon.

A natural candidate is Hamiltonian Monte Carlo. It uses gradients and can move across all parameters at once. Next to it, the Gibbs sampler, which updates coordinates one at a time, admittedly looks rather modest. But what if some of its slowness comes from repeating the same work, and we could optimize that away?

That is exactly the question Son Luu and colleagues explore in “Is Gibbs sampling faster than Hamiltonian Monte Carlo on GLMs?” They show how caching intermediate computations changes the cost of a Gibbs step. In the best case, the speedup reaches roughly 300x. To understand why, all we need is one short formula and a way to measure how useful our samples are.

![Conventional Gibbs recomputes the sum, cached Gibbs updates one term, and Hamiltonian Monte Carlo moves coordinates together.](/images/blog/gibbs-makes-a-comeback/gibbs-overview.png)

## What Does a Useful Sample Cost?

MCMC builds a chain of states, each representing another set of model coefficients. Under suitable conditions, this chain lets us estimate various properties of the target distribution.

But neighboring states are dependent. When the algorithm is just getting started, N recorded vectors may contain far less information than N independent observations.

Let's put a number on that with the **effective sample size**, or ESS. It tells us how many independent observations would give roughly the same estimation accuracy for the quantity we care about. That makes **seconds per ESS** a sensible measure of cost:

$$
\text{time per ESS} = \frac{\text{runtime}}{\text{ESS}}.
$$

Consider this example:

**Algorithm 1**

Takes 10 seconds and produces an ESS of 100.

**Algorithm 2**

Takes 2 seconds and produces an ESS of 50.

The second produces fewer useful samples, but each costs less: 0.04 seconds instead of 0.1. This is the logic the authors use to compare the methods.

## Two Ways to Explore a Distribution

Gibbs sampling changes parameters one at a time. Hold every coefficient except the first fixed, then update the first. Next, update the second using the new value of the first. Keep going until you reach the last coordinate.

In ideal Gibbs sampling, each update is an exact draw from the conditional distribution. The paper's experiments use a more practical approach: *slice sampling* within each coordinate. Intuitively, it picks a random horizontal slice under the density curve and looks for a new position within the allowed part of that slice. This update preserves the desired conditional distribution, but it should not be confused with an independent, exact draw from it.

![Slice sampling draws a height below the density at the current point, then draws a new point within the slice at that height.](/images/blog/gibbs-makes-a-comeback/slice-sampling.png)

Unlike Gibbs sampling, HMC uses momentum and gradient information. It introduces an auxiliary momentum variable and then computes a trajectory. This allows many coordinates to change together in a coordinated way.

## Don't Recompute the Whole Sum for One Changed Term

Generalized linear models, or GLMs, start with a linear combination of features:

$$
\eta_i = x_{i1}\theta_1 + \dots + x_{id}\theta_d.
$$

Here, $i$ indexes observations, $d$ is the parameter dimension, and $\theta$ contains the current parameter values. In logistic regression, for example, the sigmoid turns this sum into a class probability: $p_i = 1/(1+e^{-\eta_i})$.

Updating one coefficient changes the probabilities for every observation. A conventional implementation recomputes the entire sum of $d$ terms for each one. Across $n$ observations, that costs $O(nd)$. Repeat this for every coordinate, and a full sweep costs $O(nd^2)$. That's expensive.

But notice that exactly one term in each sum has changed. So we only need to cache the current $\eta_i$ values and update them like this:

$$
\boxed{\eta_i' = \eta_i + x_{ij}(\theta_j' - \theta_j).}
$$

Think of updating a shopping cart total after changing the quantity of one item. You already know the old total. All you need to account for is the difference.

The effect on computational complexity is substantial:

| Computation | Full recomputation | With cached $X\theta$ |
|---|---:|---:|
| Linear sum for one observation | $O(d)$ | $O(1)$ |
| Likelihood across all observations | $O(nd)$ | $O(n)$ |
| Full sweep over coordinates | $O(nd^2)$ | $O(nd)$ |

There is a price for this performance boost: the cache requires $O(n)$ additional memory.

The authors call this approach **Compute Graph Gibbs**, or **CGGibbs**. A probabilistic graph tells us which variables depend on one another. A computational graph reveals finer details: which multiplications and sums have already been computed, and exactly what needs updating. The nice part is that the transformation is algebraically exact. There is no need to approximate the target density to get the speedup.

## Where Did the Quadratic Cost Go?

Let's start with the most straightforward test. The authors generate logistic regression problems with 2 to 4096 parameters and measure the time needed for 1000 full sweeps. This comparison only includes Gibbs implementations.

![Time for 1,000 CGGibbs sweeps grows roughly linearly with parameter count while the other samplers approach quadratic growth.](/images/blog/gibbs-makes-a-comeback/scaling.png)

The blue CGGibbs curve roughly follows the linear reference line. As the dimension increases, the other implementations approach quadratic growth.

That is a fundamental difference. With linear scaling, doubling the number of parameters roughly doubles the work. With quadratic scaling, it multiplies the work by four. The accumulated savings are especially visible on the right, where the number of parameters reaches the thousands.

Of course, this plot confirms the computational speedup. It does not yet tell us how much information the resulting states contain. For that, we need to return to ESS.

## The Lead Changes Mid-Race

The **colon** dataset contains 62 observations and 2000 gene expression features. The authors randomly shuffle the features and take progressively longer prefixes of that list. For each resulting problem, they compare CGGibbs with Stan NUTS.

![On the colon dataset, Stan NUTS takes less time per effective sample with few predictors and CGGibbs wins with many.](/images/blog/gibbs-makes-a-comeback/colon.png)

NUTS wins on the left. With relatively few parameters, its more expensive moves pay off. Then the gap narrows, and CGGibbs takes the lead at higher dimensions.

## Why More Parameters Can Sometimes Help

Gibbs has a familiar weakness. If two parameters are strongly related, plausible states may lie along a narrow, tilted band. Moving one coordinate at a time through that band is awkward. Gibbs ends up taking many short steps, while HMC can coordinate changes across parameters and travel farther.

Theory helps explain the tradeoff: CGGibbs scales favorably with the number of parameters, while well-tuned HMC can handle increasingly difficult geometry better.

Now for an intriguing observation from the experiments.

![Sweeps per effective sample peak at different predictor counts for sample sizes 8, 16, and 32, then decline.](/images/blog/gibbs-makes-a-comeback/sweeps.png)

Beyond a certain point, the number of sweeps per useful sample starts to decrease. The authors link this to the conditioning stabilizing, or even improving, as the problem enters a regime with more features than observations.

## That 300x Speedup

A single dataset could have been a lucky exception. So the authors compare the methods across 12 binary classification tasks involving gene expression, text, digit recognition, and other data.

Here are a few examples of the problem sizes:

| Dataset | Observations | Features | Data type |
|---|---:|---:|---|
| colon | 62 | 2000 | Gene expression |
| GLI_85 | 85 | 22,283 | Gene expression |
| BASEHOCK | 1993 | 4862 | Text |
| gisette | 7000 | 5000 | Digit recognition |

![Runtime per 100 effective samples across datasets. Points below the diagonal favor CGGibbs and points above favor Stan NUTS.](/images/blog/gibbs-makes-a-comeback/datasets.png)

The diagonal means equal runtime. A point below it is a win for CGGibbs, while a point above it is a win for NUTS. The farther a point lies from the diagonal, the larger the difference. Most points fall on the CGGibbs side. The exception in this plot is **madelon**. Overall, the authors report an advantage on 11 of the 12 datasets, with a speedup of roughly 300x in the best case. The method looks particularly compelling on problems with many features relative to the number of observations.

## What to Take Into Your Own Work

If you have a GLM with thousands of features, especially more features than observations, an efficient coordinate-wise sampler is worth trying. The implementation needs to actually reuse computations. Simply choosing a method called Gibbs is not enough.

With strong correlations, HMC remains a serious contender. A fast sweep through the coordinates may offer little benefit if the chain struggles to move along narrow directions in the distribution. Compare methods using ESS per unit of time for the quantities you care about, while accounting for convergence diagnostics and adaptation costs.

Caching also has limits. It makes each coordinate update cheaper, but it does not change the path the sampler takes through the distribution. Strong correlations can still leave it shuffling along in tiny steps. The savings rely on being able to update intermediate computations cheaply, as we can with a GLM's linear predictor. They do not automatically carry over to every model. And slice sampling may need several density evaluations per update, so the cost of a sweep still depends on how much work those inner steps require.

The most interesting lesson here goes beyond this particular contest. How we represent computations can change our practical assessment of an algorithm. Gibbs looks expensive when each small step triggers a large recomputation. Cache a sum you have already calculated, and an old method becomes competitive again.

So... before designing a more elaborate trajectory through parameter space, it can be worth checking how many times your algorithm adds up the same numbers.
