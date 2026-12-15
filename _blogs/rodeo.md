---
edit: true
title: "Taming the Noise: How Discrete Stein Operators Make Training Discrete Neural Nets Smooth"
lang: en
date: 2026-12-15
read_time: 8
authors:
  - Lina Gorbunova
summary: "Backpropagating through discrete random variables usually feels like steering a car in a hurricane. Here is how RODEO uses Markov chains and Stein operators to calm the storm - without extra evaluations of the target function or biased approximations."
tags:
  - discrete Stein operators
  - gradient estimation
  - RODEO
  - variance reduction
  - discrete VAEs
cover: /images/blog/rodeo/Mem.jpeg
---

Modern deep learning thrives on a remarkably simple engine: compose millions of smooth, differentiable functions together, compute a scalar loss at the end, and let automatic differentiation propagate gradients backward through every single weight. As long as every operation on the path from input to loss is continuous, gradient descent works like magic.

The moment your neural network has to make a **discrete choice**, that smooth highway hits a brick wall.

Think about how pervasive discrete latent variables and discrete actions actually are across machine learning:

- **Generative Modeling & Representation Learning:** Discrete Variational Autoencoders (VAEs), Vector-Quantized VAEs (VQ-VAEs), and binary latent factor models represent concepts as distinct symbols, switches, or codebook indices rather than blurry continuous vectors.
- **Neural Combinatorial Optimization:** Solving routing problems, graph partitioning, circuit placement, or scheduling requires a policy network to output discrete binary decisions (e.g., whether an edge belongs to a tour or a node belongs to a cluster).
- **Reinforcement Learning & Structured Prediction:** Generating text tokens sequentially, selecting discrete actions in control environments, or routing inputs dynamically across expert sub-networks (Mixture-of-Experts) all involve sampling from categorical or Bernoulli distributions.
- **Scientific Simulation & Drug Discovery:** Designing discrete molecular graphs, DNA sequences, or Ising spin configurations means optimizing objectives that are defined over discrete spaces.

In all of these settings, the core mathematical problem looks deceptively clean. We have a parametric discrete distribution $q_\eta(x)$ - for example, a neural network encoder outputting logits $\eta$ for $d$ binary or categorical variables $x$ — and we want to minimize (or maximize) an expected objective:

$$
\mathcal{L}(\eta) = \mathbb{E}_{x \sim q_\eta}\big[f(x)\big].
$$

To train the parameters $\eta$ with Adam or SGD, we need the gradient $\nabla_\eta \mathcal{L}(\eta)$.

A note on the setting used throughout this post (and in the RODEO paper): $f$ is assumed to be a *differentiable function of real-valued inputs* $x \in \mathbb{R}^d$ that is only ever *evaluated* at discrete points $x \in \mathcal{X}^d$. This is exactly the situation in discrete VAEs, where $f$ is built from the decoder. Plain REINFORCE, by contrast, does not need any differentiability of $f$.

*This post is an explanatory retelling of the paper "Gradient Estimation with Discrete Stein Operators" by Jiaxin Shi, Yuhao Zhou, Jessica Hwang, Michalis K. Titsias, and Lester Mackey (NeurIPS 2022). All methods and experimental results described here are due to the authors of the paper; see the reference at the end of the post.*


## The Great Divide: Continuous Reparameterization vs. Discrete Sampling

When $x$ is continuous, such as a Gaussian latent vector $x \sim \mathcal{N}(\mu_\eta, \sigma_\eta^2)$, we use the **reparameterization trick**. We rewrite $x = \mu_\eta + \sigma_\eta \odot \epsilon$ with $\epsilon \sim \mathcal{N}(0, I)$, pushing the randomness outside the computation graph. Because $f(x)$ is differentiable with respect to $x$, gradients flow straight through $f$ into $\eta$. The resulting estimator is *unbiased*, exploits the exact local geometry $\nabla_x f(x)$, and exhibits remarkably low variance.

When $x$ is discrete, sampling involves step functions or $\arg\max$ operations whose derivatives are zero almost everywhere and undefined at the jump discontinuities. Practitioners are traditionally forced into a painful dilemma between two imperfect families of estimators:

1. **Biased Continuous Relaxations (Gumbel-Softmax / Concrete):** You replace discrete samples with continuous approximations controlled by a temperature parameter $\tau$. While gradients flow smoothly, you pay two heavy prices: first, the gradient is *biased*, which can degrade final test performance or cause discretization gaps at inference time; second, many real-world objectives $f(x)$ (such as executing code, querying a simulator, or indexing a lookup table) are only defined on strict discrete inputs and cannot be evaluated on soft probability vectors.
2. **Unbiased Score-Function Estimators (REINFORCE):** By applying the log-derivative trick, we obtain an estimator that requires zero differentiability of $f(x)$ and stays strictly unbiased:

   $$
   \nabla_\eta \mathbb{E}_{q_\eta}\big[f(x)\big] = \mathbb{E}_{q_\eta}\Big[f(x)\,\nabla_\eta \log q_\eta(x)\Big].
   $$

The catch? **Catastrophic gradient variance.** Because REINFORCE treats $f(x)$ purely as a scalar reward without knowing how $f$ behaves on neighboring states, individual gradient estimates bounce around wildly. Training becomes agonizingly slow, requires tiny learning rates or huge batch sizes, and frequently stalls in poor local optima.

## Why Control Variates Matter — And Where Existing Ones Fall Short

The standard way to rescue REINFORCE without introducing bias is to subtract a **control variate**: a random variable $c(x)$ whose expectation under $q_\eta(x)$ is known analytically to be zero (\(\mathbb{E}&#95;{q_\eta}[c(x)] = 0\), so subtracting it leaves the expected gradient untouched:

$$
\hat{g}(x) = f(x)\,\nabla_\eta \log q_\eta(x) - c(x), \qquad \mathbb{E}_{q_\eta}[\hat{g}(x)] = \nabla_\eta \mathbb{E}_{q_\eta}[f(x)].
$$

If $c(x)$ is strongly positively correlated with $f(x)\nabla_\eta \log q_\eta(x)$, the variance $\text{Var}(\hat{g}(x))$ drops dramatically.

Prior methods like **RELAX** learned a neural network control variate built on top of a continuous relaxation, but this required *extra evaluations* of the target function $f$ (three evaluations of $f$ per training step in the comparisons below). Other methods like **DisARM** and **ARMS** achieved strong variance reduction through antithetic sampling, but are designed for Bernoulli (binary) variables and cannot naturally handle categorical or ordinal ones.

In their NeurIPS 2022 Outstanding Paper, Shi et al. introduced **RODEO** (*RLOO with Discrete StEin Operators*, from the paper *Gradient Estimation with Discrete Stein Operators*). RODEO builds flexible, neural-network-parameterized control variates from Stein operators, which can be defined for general discrete distributions (binary, categorical, or ordinal). It does not rely on a continuous reparameterization of the distribution, and it requires **no additional evaluations** of the target objective $f(x)$ compared with the standard REINFORCE leave-one-out estimator. The paper's experiments focus on binary latent variables.

## The Core Intuition: Zero-Mean Noise Cancelers on a Graph

How can you plug a flexible neural network $h(x)$ into a control variate for a discrete distribution $q(x)$ and still guarantee mathematically that its expectation is *strictly zero*?

Let us build the intuition visually, without heavy measure theory.

Imagine the entire discrete state space $\mathcal{X}^d$ (for example, all $2^d$ binary bitstrings of length $d$) as a giant network of rooms connected by doorways. Suppose you release a random walker into this building whose movement rules - transition rates $A_{xy}$ from room $x$ to neighboring room $y$ - are carefully calibrated so that, over time, the fraction of time the walker spends in room $x$ equals our exact probability $q(x)$. In probability theory, $q(x)$ is the **stationary distribution** of this continuous-time Markov chain.

When a Markov chain sits in stationary equilibrium, a fundamental balance law holds: on average, the total flow of probability mass leaving every room equals the total flow entering it.

Now suppose we assign a numerical score $h(x)$ to every room $x$ using a cheap, fast neural network that approximates our expensive objective $f(x)$. Standing in room $x$, we look through all connected doorways to neighboring rooms $y$ and compute the rate-weighted net change in $h$:

$$
(\mathcal{A}h)(x) = \sum_{y \neq x} A_{xy}\Big(h(y) - h(x)\Big).
$$

Because the underlying random walk is in equilibrium under $q(x)$, every jump $x \to y$ contributing $+A_{xy}(h(y)-h(x))$ is balanced in expectation by reverse transitions. As a result, for *any* bounded function $h(x)$ whatsoever, the average of $(\mathcal{A}h)(x)$ across $x \sim q(x)$ is **identically zero**:

$$
\mathbb{E}_{x \sim q}\big[(\mathcal{A}h)(x)\big] = 0.
$$

This linear operator $\mathcal{A}$ is called a **Discrete Stein Operator**. Think of it as an active noise-canceling filter for gradient estimation:

- **Zero Bias Guaranteed:** No matter how imperfect the surrogate $h$ is during early training, $\mathbb{E}_q[(\mathcal{A}h)(x)] = 0$ holds by construction. (In RODEO the surrogate used for sample $x^{(k)}$ is built only from the *other* samples, so that it is independent of $x^{(k)}$ and this identity still applies; see below.)
- **Rich Local Sensitivity:** Unlike simple scalar baselines that only shift $f(x)$ by a constant, $(\mathcal{A}h)(x)$ probes how the surrogate changes across immediate discrete neighbors $y$ of $x$, capturing local slope information analogous to $\nabla_x f(x)$ in continuous reparameterization!
- **No Extra Calls to $f(x)$:** Evaluating $(\mathcal{A}h)(x)$ only queries a cheap surrogate network on neighboring states. Its inputs are function values and gradients of $f$ that were already computed for the other samples, so no additional call to the expensive decoder, simulator, or reward function $f$ is needed.

## Three Flavors of Discrete Stein Operators

Depending on the structure of your discrete variables - binary switches, ordered integers, or large unordered categories — you want a Markov chain whose neighborhood is both informative and fast to evaluate. Shi et al. give a general recipe for building discrete Stein operators from Markov chains, generalizing a long line of prior work (including operators from Zanella, and from the literature on birth-death processes). Three of them are the most practical, and each is defined by a single clean formula over a $d$-dimensional state $x = (x_1, \dots, x_d)$:

### 1. Gibbs Stein Operator (Binary & Small Categorical Spaces)

Modeled after a random-scan Gibbs sampler, this operator picks a coordinate $i \in \{1,\dots,d\}$ uniformly at random and resamples $x_i$ from its conditional distribution $q(y_i \mid x_{-i})$:

$$
(\mathcal{A}_{\text{Gibbs}} h)(x) = \frac{1}{d} \sum_{i=1}^d \sum_{y_i \in \mathcal{X}} q(y_i \mid x_{-i}) \Big(h(x_{-i}, y_i) - h(x)\Big).
$$

**Why it shines:** When $x$ is binary ($\mathcal{X} = \{0, 1\}$), each coordinate has only one flipped neighbor ($1 - x_i$), so the operator only needs the surrogate at the $d$ one-bit-flipped neighbors of $x$ (in the paper's implementation this amounts to $2d$ evaluations of the two small auxiliary functions $H$ and $H^\star$ introduced below). Moreover, for a factorized distribution $q(x) = \prod_{i=1}^d q_i(x_i)$, the conditional $q(y_i \mid x_{-i})$ simplifies directly to the marginal $q_i(y_i)$. The authors use the Gibbs operator as the default in all their experiments.

### 2. Birth-Death Stein Operator (Ordered / Ordinal Variables)

When variables take many ordered values $x_i \in \{s_0, s_1, \dots, s_{m-1}\}$ (such as discretized pixel intensities, token counts, or quantized latents), summing over all $m$ states in Gibbs becomes expensive. Instead, the Birth-Death operator restricts transitions to the immediate neighbors $\text{inc}_i(x)$ (moving $x_i$ to the next value) and $\text{dec}_i(x)$ (moving $x_i$ to the previous value), where the indices wrap around modulo $m$:

$$
(\mathcal{A}_{\text{BD}} h)(x) = \frac{1}{d} \sum_{i=1}^d \Big[ b_{i,x}\big(h(\text{inc}_i(x)) - h(x)\big) + d_{i,x}\big(h(\text{dec}_i(x)) - h(x)\big) \Big],
$$

with birth rates {% raw %}$b_{i,x} = q(\text{inc}&#95;i(x))/q(x)${% endraw %} and death rates {% raw %}$d_{i,x} = 1${% endraw %}, which make $q$ a stationary distribution of the resulting product birth-death process. This reduces the number of neighbor queries per dimension from $m$ down to $2$, regardless of how fine the discretization grid is. Note that it uses the ratio {% raw %}$q(\text{inc}&#95;i(x))/q(x)${% endraw %}, which is unbounded; for large $m$ the authors actually recommend the numerically safer Barker operator below, run on the same {% raw %}$\{\text{inc}_i, \text{dec}_i\}$ {% endraw %}neighborhood.

### 3. Barker Stein Operator (General High-Cardinality Spaces)

For discrete spaces where $m$ is large, we can define a sparse neighborhood $\mathcal{N}_x$ (for instance $\mathcal{N}_x = \{\text{inc}_i(x), \text{dec}_i(x) : i \in [d]\}$, or a small subset of candidate moves per coordinate) and weight transitions using the bounded Barker balancing function $\kappa(t) = \frac{t}{1+t}$ evaluated at $t = q(y)/q(x)$:

$$
(\mathcal{A}_{\text{Barker}} h)(x) = \sum_{y \in \mathcal{N}_x,\, y \neq x} \frac{q(y)}{q(x) + q(y)} \Big(h(y) - h(x)\Big).
$$

**Why it shines:** Unlike the difference and minimum-probability-flow (MPF) operators, which use the unbounded ratio $q(y)/q(x)$ and can explode numerically when $q(x)$ is tiny, the Barker weight $\frac{q(y)}{q(x)+q(y)}$ always stays cleanly inside $(0, 1)$, ensuring rock-solid numerical stability during neural network training. For binary variables with a one-bit-flip neighborhood it behaves almost identically to the Gibbs operator.

## Inside RODEO: Combining Stein Operators with Leave-One-Out

How does RODEO turn a Stein operator $\mathcal{A}$ into an actual gradient estimator? Suppose we draw $K \ge 2$ independent samples $x^{(1)}, \dots, x^{(K)} \sim q_\eta(x)$ (the paper uses $K=2$ and $K=3$).

A classic multi-sample baseline is **REINFORCE Leave-One-Out (RLOO)**, which uses the average of the other $K-1$ samples' function values as a baseline for sample $k$. RODEO upgrades RLOO by inserting *two* complementary Stein control variates into the estimator, following the Double CV idea:

1. **A Local Stein Control Variate:** Applied to the leave-one-out terms, $f(x^{(j)}) + (\mathcal{A}h_j)(x^{(j)})$, so that the baseline built from the other $K-1$ samples has lower variance.
2. **A Global Stein Control Variate:** A mean-zero term $(\mathcal{A}\tilde{h}^\star_k)(x^{(k)})$ added to the estimate for sample $k$, canceling a large part of the gradient noise of the score term.

Putting both together, the RODEO estimator reads

$$
\begin{aligned}
\hat{g} = \frac{1}{K}\sum_{k=1}^K \Bigg[ & \Big( f(x^{(k)}) - \frac{1}{K-1}\sum_{j \neq k}\big( f(x^{(j)}) + (\mathcal{A}h_j)(x^{(j)}) \big) \Big)\,\nabla_\eta \log q_\eta(x^{(k)}) \\
& + (\mathcal{A}\tilde{h}^\star_k)(x^{(k)}) \Bigg],
\end{aligned}
$$

where $\tilde{h}^\star_k(y) = h^\star_k(y)\,\nabla_\eta \log q_\eta(y)$. The functions $h_k$ and $h^\star_k$ are scalar-valued cheap surrogates for $f$, described next. The estimator is unbiased for {% raw %}$\nabla_\eta \mathbb{E}&#95;{q_\eta}[f(x)]${% endraw %}.

### Two Smart Tricks That Make RODEO Fast and Accurate

To ensure the surrogate functions track $f(x)$ closely without extra evaluations of $f$ and without breaking unbiasedness, RODEO incorporates two clever design choices:

- **Surrogates Built From the Other Samples' Values and Gradients:** In models like discrete VAEs, $f(x) = \log p_\theta(y, x) - \log q_\eta(x \mid y)$ is evaluated at discrete $x$, but its formula is differentiable in $x$. Since PyTorch/JAX already computes $\nabla_x f(x^{(j)})$ during the backward pass used to train $\theta$, this gradient comes "for free". For sample $k$, RODEO defines the surrogates through a small neural network $H$ (and $H^\star$ for the global term):

  $$
  h_k(y) = \frac{1}{K-1}\sum_{j \neq k} H\Big(f(x^{(j)}),\; \nabla f(x^{(j)})^\top (y - x^{(j)})\Big),
  $$

  and analogously $h^\star_k$ with $H^\star$. Here $y$ ranges over $x^{(k)}$ and its neighbors in the Markov chain. The inputs to $H$ are the already-computed value $f(x^{(j)})$ and the first-order Taylor term $\nabla f(x^{(j)})^\top (y - x^{(j)})$, so the network learns how to combine them nonlinearly. In the paper's experiments, $H$ and $H^\star$ share one small MLP with two outputs (a single hidden layer of 100 units and a two-dimensional input). The sum deliberately *leaves out* the sample $x^{(k)}$ itself: this keeps $h_k$ independent of $x^{(k)}$, which is exactly what guarantees {% raw %}$\mathbb{E}&#95;{q_\eta}\big[\tfrac{1}{K}\sum_k (\mathcal{A}\tilde{h}_k)(x^{(k)})\big] = 0${% endraw %} and hence an unbiased estimator. Because {% raw %}$\nabla f${% endraw %} enters the surrogate, this construction requires $f$ to be differentiable; designing surrogates that do not use derivative information is left by the authors for future work.

- **Online Variance Minimization:** How do we train the surrogate parameters $\gamma$ of $H$ and $H^\star$? Notice that because $\mathbb{E}[\hat{g}] = \nabla_\eta \mathcal{L}(\eta)$ is independent of $\gamma$, minimizing the trace of the gradient covariance matrix $\text{Tr}(\text{Cov}(\hat{g}))$ is mathematically equivalent to minimizing $\mathbb{E}[\Vert \hat{g} \Vert_2^2]$! So $\gamma$ is updated after every step of $\eta$ simply by taking a gradient step on $\Vert \hat{g} \Vert_2^2$.

```python
# 1. Sample K discrete latent vectors from q_eta (e.g., K=2 Bernoulli samples)
samples = q_eta.sample((K,))                  # shape: [K, batch_size, D]

# 2. Single forward + backward pass of target f_theta on the K samples
#    (no additional evaluations of f_theta compared with plain RLOO)
f_vals, grad_f_x = value_and_grad_x(f_theta, samples)

# 3. Evaluate the small surrogate network H_gamma at each sample and its
#    1-step Markov neighbors, using the f values and gradients of the
#    OTHER samples, and assemble the zero-mean local & global Stein CVs
cv_local, cv_global = discrete_stein_cv(
    q_eta=q_eta,
    samples=samples,
    f_vals=f_vals,
    grad_f_x=grad_f_x,
    surrogate_net=H_gamma,
    operator="gibbs"  # or "birth_death" / "barker"
)

# 4. Unbiased RODEO gradient for model parameters eta
grad_eta = compute_rodeo_gradient(q_eta, samples, f_vals, cv_local, cv_global)

# 5. Train surrogate H_gamma online by directly minimizing gradient norm ||g||^2
surrogate_loss = (grad_eta ** 2).sum(dim=-1).mean()
```

## Benchmarks: Does Lower Variance Actually Build Better Models?

In gradient estimation research, lower variance in theory is not enough — what matters is whether an estimator trains deeper, more expressive neural networks to better objectives on real datasets within the same compute budget.

Shi et al. evaluated RODEO on **15 benchmark tasks**, including binary VAEs with one or more stochastic layers, comparing it against the strongest unbiased estimators in the literature. In most cases, and with the same number of function evaluations, RODEO delivers lower variance and better training objectives. The baselines are:

- **DisARM / ARMS:** Antithetic multi-sample estimators for binary variables (DisARM for $K=2$, ARMS for $K>2$).
- **Double CV:** A dual control variate baseline for REINFORCE leave-one-out estimators with linear control variates.
- **RELAX:** Neural control variate built on a continuous relaxation (note: RELAX uses three evaluations of $f$ per training step, which is why it is compared against the $K=3$ estimators, each of which also uses three evaluations).
- **RLOO:** The plain REINFORCE leave-one-out baseline. It is omitted from the main comparisons because Double CV consistently outperforms it, but it appears in the ablation study below.

### Experiment 1: Single-Layer Bernoulli VAEs

The authors trained single-layer discrete VAEs with $200$ binary stochastic latent units on **MNIST**, **Fashion-MNIST**, and **Omniglot**, with dynamically binarized data and Bernoulli likelihoods, matching the number of target function evaluations across all competing methods. The figure below shows gradient variance and training ELBO on binarized MNIST for $K=2$ and $K=3$.

![Training binary latent VAEs with 2 or 3 f evaluations per step on binarized MNIST]({{ site.baseurl_root }}/images/blog/rodeo/fig1.png)

**What this experiment shows:**

- **$K=2$ (vs. DisARM, Double CV):** RODEO reaches the best training ELBO on all three datasets and beats DisARM and Double CV by a large margin in gradient variance on MNIST. On Bernoulli likelihoods the ELBO gaps are small (often comparable to the reported standard errors over 5 runs); the variance gap is the more striking one.
- **$K=3$ (vs. ARMS, Double CV, RELAX):** RODEO generally has the lowest variance and the best final training performance in 5 out of 6 tasks. Even though RELAX is often very strong in prior work, using the same number of function evaluations in other estimators brings larger gains on dynamically binarized datasets.

### Experiment 2: Gaussian-Likelihood VAEs on Non-Binarized Data

Next, the same single-layer VAEs with $200$ binary latent units were trained on non-binarized data with continuous Gaussian likelihoods. Here gradient estimates suffer from even higher variance, because $f(x)$ can take a very large range of values.

![Training binary latent VAEs with Gaussian likelihoods, K = 2, and non-binarized datasets]({{ site.baseurl_root }}/images/blog/rodeo/fig2.png)

**Interpreting the results:**

- **Clear gains at $K=2$:** RODEO has substantially lower gradient variance than DisARM and Double CV, which translates into significant improvements in training ELBO. For example, on MNIST the final training ELBO is about $682.0$ for RODEO versus $676.9$ for Double CV and $668.0$ for DisARM. RODEO also gives the best test-set performance in all six $K=2$ settings.
- **Clear gains at $K=3$:** On MNIST the final training ELBO is about $692.4$ for RODEO versus $683.6$ for ARMS, $686.5$ for Double CV and $688.6$ for RELAX (which uses three evaluations as well). RELAX remains slightly ahead only on Omniglot ($462.2$ versus $461.9$).

### Experiment 3: Hierarchical Binary VAEs

To investigate how RODEO scales to hierarchical discrete latent variable models, the authors followed DisARM and trained VAEs with 2, 3, and 4 stochastic layers, each consisting of $200$ Bernoulli variables, using $K=2$ on dynamically binarized MNIST, Fashion-MNIST, and Omniglot. Each stochastic layer gets its own control-variate network with the same architecture as in the single-layer experiments.

![Training hierarchical binary latent VAEs with four stochastic layers on Fashion-MNIST]({{ site.baseurl_root }}/images/blog/rodeo/fig3.png)

**What this experiment shows:** RODEO generally achieves the best training ELBOs compared with DisARM and Double CV. The variance curves are more nuanced: Double CV starts with lower variance than DisARM, but the gap diminishes after around 100K steps, and DisARM performs better later in training. RODEO has the lowest variance in both phases on all datasets except Omniglot, where DisARM overtakes it in the long run.

### Experiment 4: Ablation Study

Finally, an ablation study with binary latent VAEs and $K=2$ isolates the contribution of each RODEO component.

![Ablation study of impact of RODEO components]({{ site.baseurl_root }}/images/blog/rodeo/fig4.png)

- **Choice of Stein operator (a):** The less stable difference and MPF operators lead to significantly higher gradient variance and worse training ELBOs on non-binarized MNIST, and even to divergent training on binarized MNIST. The Barker operator with a neighborhood of one differing coordinate gives results very similar to the Gibbs operator.
- **LOO baseline and global/local CVs (b):** Keeping only the LOO baseline is equivalent to standard RLOO. The global and local Stein control variates both reduce variance and have complementary effects, and, remarkably, the global Stein CV alone already outperforms RLOO.
- **Surrogate functions (c):** Replacing the surrogate in RELAX with RODEO's surrogate (which needs only one evaluation of $f$ per sample) and comparing it to RODEO shows consistent improvements for RODEO. Since the surrogates are then matched, this gain is attributed to the Stein and double-CV components. Using two hidden layers instead of one in the surrogate network gave no significant additional variance reduction.

### What Does It Cost?

The Gibbs operator evaluates the auxiliary networks $H$ and $H^\star$ at many neighbors, so RODEO is not free in wall-clock time. On binarized MNIST, RODEO with $K=3$ runs in nearly the same time as RELAX, while with $K=2$ it is about 1.5 times slower than Double CV and DisARM. The extra cost is relative: the auxiliary network is tiny compared with the VAE, and its share of the runtime shrinks as $f$ becomes more expensive. With a ResNet VAE, RODEO and RLOO have very close per-iteration times (0.025s versus 0.023s), and RODEO reaches better training ELBOs than RLOO in the same amount of time.

## Practical Takeaways: When Should You Reach for RODEO?

If you are working on machine learning models with discrete stochastic components, how should you decide whether RODEO belongs in your toolbox?

- **Use RODEO when you need unbiased gradients and $f$ is differentiable:** If you are training discrete VAEs or similar models where Gumbel-Softmax bias hurts, RODEO gives you unbiased gradients with low variance, provided $f$ is a differentiable function of real-valued inputs that you only evaluate at discrete points (as with a VAE decoder). If $f$ is a pure black box without usable derivatives, RODEO as described in the paper does not directly apply; the authors list surrogates without derivative information as future work.
- **Pick the right operator for your variable geometry** (following the authors' recommendations):
  - Binary variables, or variables with a small number of values: use the **Gibbs Stein operator** (the default in all experiments).
  - Variables with many values: use the **Barker Stein operator** with a sparse neighborhood such as $\{\text{inc}_i, \text{dec}_i\}$, so neighbor cost stays small and weights stay bounded. The birth-death operator describes the same neighborhood structure for ordered variables.
  - Avoid the difference and MPF operators; their unbounded probability ratios caused instability in the ablation.
  - All experiments in the paper use binary latent variables, so this guidance for larger numbers of values rests on the construction rather than on experiments.
- **Start with $K=2$ or $K=3$:** These are the settings evaluated in the paper. The surrogate must be evaluated at $K-1$ locations, so its cost grows with $K$; the authors suggest alternative surrogates with constant cost, and subsampling neighbors in the Stein operator (a speed-variance trade-off), as ways to reduce this.

By bridging continuous-time Markov chains with online neural surrogates, RODEO turns one of deep learning's noisiest optimization bottlenecks into a principled routine whose overhead is modest whenever the target function $f$ is much more expensive than the small surrogate network.

**Code & Reproducibility:** Python code replicating all experiments from the paper is available at [https://github.com/thjashin/rodeo](https://github.com/thjashin/rodeo).

## Reference

This post is based on the following paper:

Jiaxin Shi, Yuhao Zhou, Jessica Hwang, Michalis K. Titsias, and Lester Mackey. *Gradient Estimation with Discrete Stein Operators*. In Advances in Neural Information Processing Systems 35 (NeurIPS 2022). [https://proceedings.neurips.cc/paper_files/paper/2022/file/a5a5b0ff87c59172a13342d428b1e033-Paper-Conference.pdf](https://proceedings.neurips.cc/paper_files/paper/2022/file/a5a5b0ff87c59172a13342d428b1e033-Paper-Conference.pdf)