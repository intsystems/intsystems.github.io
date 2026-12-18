---
edit: true
title: "ReinMax: Training Neural Networks Through Discrete Choices"
lang: en
date: 2026-12-18
read_time: 8
authors:
  - Daniil Kazachkov
summary: "Why can Straight-Through push a network toward the worse of two choices? A two-point example shows how the trapezoidal rule can fix the gradient."
tags:
  - Gradient estimation
  - Discrete latent variables
  - Deep learning
cover: /images/blog/reinmax/binary_gradient.png
---

Imagine a network that can pick either 0 or 1. We’ve tried both. Picking 0 gives a lower loss, and the network already picks it 80% of the time. What happens if we let it train a little longer?

You’d expect to see more zeros. Yet in the example we’ll work through, gradient descent with the popular Straight-Through (ST) estimator nudges the network toward **picking 1 more often**. We’ll see why on paper and then check the result in PyTorch.

This post explores [*Bridging Discrete and Backpropagation: Straight-Through and Beyond*](https://arxiv.org/abs/2304.08612v3) by Liyuan Liu, Chengyu Dong, Xiaodong Liu, Bin Yu and Jianfeng Gao (NeurIPS 2023). Here’s the [authors’ implementation](https://github.com/microsoft/ReinMax).

## Where does the gradient stop?

Suppose a network picks one vector from a vocabulary. It produces logits $\theta$, converts them into probabilities $\pi = \operatorname{softmax}(\theta)$ and samples an index $i$. We can represent the choice as a one-hot vector $D=e_i$. Multiplying it by the embedding matrix gives us the row we want.

A small change in the logits changes the probabilities smoothly. Hold the random draw fixed, though, and the index either stays put or jumps to another value. How do we decide which way to move the logits?

Let’s look at the expected loss over all possible choices and differentiate it:

$$
\mathcal L(\theta)=\mathbb E[f(D)]=\sum_i\pi_i f(e_i),
\qquad
g=\nabla_\theta\mathcal L=\sum_i f(e_i)\nabla_\theta\pi_i.
$$

There’s our exact gradient. The catch is the cost. With a vocabulary of 50,000 words, a direct calculation requires evaluating the loss for every word. REINFORCE can get by with a single sample, but its estimates often have high variance. ST takes a different approach.

## How Straight-Through bridges the gap

On the forward pass, pick exactly one row. On the backward pass, let the gradient flow through $D$ as if we had used the probabilities $\pi$. One substitution does the trick:

$$
\widetilde D = D+\pi-\operatorname{sg}(\pi),
\qquad
\widehat g_{\mathrm{ST}}=J(\pi)\nabla_D f(D),
$$

where $J(\pi)=\operatorname{diag}(\pi)-\pi\pi^\top$ is the softmax Jacobian. The two copies of $\pi$ cancel on the forward pass. The stop-gradient operation $\operatorname{sg}$ blocks the derivative of the second copy, leaving the Jacobian of the first on the backward pass.

Where does $\nabla_D f(D)$ come from? The embedding matrix accepts fractional weights too. That gives us a way to compute a local slope even if the network always picks a single word. But how much does the slope at one point tell us about the loss at another?

## Where the error creeps in

Suppose we picked $e_j$. Would we have been better off picking $e_i$? The difference $f(e_i)-f(e_j)$ is hiding in the exact gradient above.

The probabilities sum to one, so $\sum_i\nabla_\theta\pi_i=0$. We can subtract the same expected loss from every term and expand it as a sum over $j$:

$$
\begin{aligned}
g &= \sum_i \bigl(f(e_i)-\mathbb E[f(D)]\bigr)\nabla_\theta\pi_i \\
  &= \sum_{i,j}\pi_j [f(e_i)-f(e_j)]\nabla_\theta\pi_i.
\end{aligned}
$$

Draw a line from $e_j$ to $e_i$. Write $d=e_i-e_j$ and let $F(s)=f(e_j+sd)$ for $0\leq s\leq 1$. Let’s estimate the entire change from the starting slope, just as we would with one forward Euler step:

$$
F(1)-F(0)\approx F'(0)=\nabla f(e_j)^\top d.
$$

Plug this back into the sum. The term involving $e_j$ vanishes when we sum over $i$, again because $\sum_i\nabla_\theta\pi_i=0$. The remaining columns $\nabla_\theta\pi_i$ form the softmax Jacobian:

$$
\begin{aligned}
g_1 &=\sum_{i,j}\pi_j [\nabla f(e_j)^\top(e_i-e_j)]\nabla_\theta\pi_i\\
    &=J(\pi)\sum_j\pi_j\nabla f(e_j)=\mathbb E[\widehat g_{\mathrm{ST}}].
\end{aligned}
$$

At temperature $\tau=1$, **ST gives us one Euler step on average** ([Theorem 3.1](https://arxiv.org/pdf/2304.08612v3#page=4)). If the slope changes sign along the way, ST can mistake an increase in loss for a decrease.

## What if we look at both ends?

Take $F(s)=(s-0.45)^2$. Starting at zero, a small step to the right really does reduce the loss. Our network, though, has to jump all the way to one. By then the curve has climbed above its starting point.

![The loss falls from 0.2025 to zero, then rises to 0.3025 at the other endpoint.]({{ site.baseurl_root }}/images/blog/reinmax/loss_difference.png)

The total change is the integral of the derivative. Heun’s method approximates it with the trapezoidal rule. We average the two endpoint slopes:

$$
F(1)-F(0)=\int_0^1 F'(s)\,ds
\approx \frac{F'(0)+F'(1)}{2}
=\frac{-0.9+1.1}{2}=0.1.
$$

![The area above the axis exceeds the area below it by 0.1. Euler predicts minus 0.9 and Heun predicts plus 0.1.]({{ site.baseurl_root }}/images/blog/reinmax/euler_heun.png)

Euler predicted a drop of 0.9. The loss actually rose by 0.1. Heun gets it exactly right because a quadratic has a linear derivative.

For a sufficiently smooth function, the local error goes from $O(\lVert d\rVert^2)$ to $O(\lVert d\rVert^3)$. There’s one snag. **How can we account for both slopes if the network sampled just one point?**

## How ReinMax gets by with one backward pass

Substituting the trapezoidal rule into the gradient gives

$$
g_2=\sum_{i,j}\frac{\pi_j}{2}
[\nabla f(e_i)+\nabla f(e_j)]^\top(e_i-e_j)\nabla_\theta\pi_i.
$$

It looks like we need two derivative evaluations. Look again at the sum. Each vertex plays both roles. Some paths start there, others end there. If we group all the terms that use the same derivative, we can evaluate it once and account for both contributions.

Let $q=(\pi+D)/2$ be the midpoint between the probability vector and the sampled vertex. At $\tau=1$, the [ReinMax estimator](https://arxiv.org/pdf/2304.08612v3#page=4) is

$$
\widehat g_{\mathrm{RM}}=
\left[2J(q)-\tfrac12 J(\pi)\right]\nabla_D f(D),
\qquad
\mathbb E[\widehat g_{\mathrm{RM}}]=g_2.
$$

We only evaluate the derivative at $D$. The matrix in brackets reweights that derivative so that averaging over draws recovers Heun’s rule ([Theorem 3.2](https://arxiv.org/pdf/2304.08612v3#page=5)). We need neither a Hessian nor a second pass through $f$.

## Why ST nudges the network toward one

Back to our two choices. Let $p=\sigma(z)$ be the probability of picking 1, with trainable logit $z$. For $f(x)=(x-0.45)^2$, picking 0 costs 0.2025 and picking 1 costs 0.3025. Every increase in $p$ raises the expected loss:

$$
\mathcal L(z)=0.2025+0.1p,\qquad
g_z=\frac{\partial\mathcal L}{\partial z}=0.1p(1-p).
$$

What does ST see? At $p=0.2$, it gets a slope of $-0.9$ with probability 80% and $+1.1$ with probability 20%. The average is $-0.5$. More generally, since $f'(x)=2x-0.9$,

$$
\mathbb E[\widehat g_{\mathrm{ST},z}]=(2p-0.9)p(1-p),\qquad
\mathbb E[\widehat g_{\mathrm{RM},z}]=0.1p(1-p).
$$

![The mean ST gradient is negative between zero and 0.45, while the mean ReinMax gradient matches the positive exact gradient.]({{ site.baseurl_root }}/images/blog/reinmax/binary_gradient.png)

In the shaded region, subtracting the mean ST gradient increases $z$ and makes the worse choice more likely.

### A quick PyTorch check

For this post I fixed $p=0.2$ and averaged gradients over 200,000 draws per estimator. The exact gradient is $+0.016$.

| Estimator | Analytical expectation | PyTorch mean |
|:---|---:|---:|
| Straight-Through | −0.080000 | −0.080616 |
| ReinMax | +0.016000 | +0.014980 |

Would another two million draws help? With ST we’d just get a more precise estimate of $-0.08$. Less noise, same wrong sign. At $p=0.45$ the mean ST gradient even vanishes, although picking 1 less often would still help. On this parabola ReinMax gets the mean right for every $p$. An individual step can still go the wrong way.

## What changes when we train a model?

### From one bit to 128

The number 0.45 comes from [the authors’ experiment](https://arxiv.org/pdf/2304.08612v3#page=7) with 128 bits and a loss of $\lvert x-0.45\rvert^r$ per bit. For $r=2$ we’ve seen why ReinMax has an advantage over ST. More interestingly, it also converges faster for $r=1.5$ and $r=3$, where the trapezoidal rule is no longer exact. Straight-Through Gumbel-Softmax (STGS) nearly catches up by the end of training.

### MNIST: Which way does the gradient point?

A variational autoencoder (VAE) learns to reconstruct a digit from a short code. For one experiment the authors gave the code four slots with eight choices each. That leaves just $8^4=4096$ codes. We can enumerate them all and compute the exact gradient.

[Figure 4 in the paper](https://arxiv.org/pdf/2304.08612v3#page=8) shows higher cosine similarity to that gradient for ReinMax, alongside faster convergence. To me this is the most convincing test in the paper. We get to see what changed in the gradient itself before comparing final scores.

![Mean training negative ELBO on MNIST. ReinMax scores 103.21, GST-1.0 scores 104.25 and ST scores 116.72.]({{ site.baseurl_root }}/images/blog/reinmax/mnist_vae.png)

*Mean training negative ELBO across six code configurations, with ten runs per configuration. Lower is better. Redrawn from [Table 2](https://arxiv.org/pdf/2304.08612v3#page=7).*

ReinMax leads on training loss in all six configurations. Its average advantage is 13.51 over plain ST but just 1.04 over its nearest competitor, GST-1.0. ReinMax also leads on average on the [test set](https://arxiv.org/pdf/2304.08612v3#page=17), although STGS beats it with 16 slots and eight choices per slot.

### Architecture search: Where did those 2.63 points come from?

Here the network chooses operations for a future model. Why is the gain so much larger on ImageNet-16-120 than on CIFAR-10? Perhaps the direction of the gradient matters more on a harder task. There are other explanations too.

![Test accuracy gains of 0.21 percentage points on CIFAR-10, 1.24 on CIFAR-100 and 2.63 on ImageNet-16-120.]({{ site.baseurl_root }}/images/blog/reinmax/nas_gain.png)

*GDAS with ReinMax versus GDAS with STGS on NATS-Bench. Test accuracy differences in percentage points, calculated from [Table 4](https://arxiv.org/pdf/2304.08612v3#page=8).*

[Appendix F.2](https://arxiv.org/pdf/2304.08612v3#page=17) reveals that the authors also fixed the temperature at 1 instead of annealing it from 10 to 0.1, and increased weight decay from 0.001 to 0.09. The STGS results came from an earlier study. To isolate the contribution of ReinMax, I’d repeat the comparison with those settings held fixed.

### ListOps: How convincing is the gain?

On the nested expression parsing task, [test accuracy](https://arxiv.org/pdf/2304.08612v3#page=7) was $68.07 \pm 1.18$% for ReinMax and $67.30 \pm 2.50$% for STGS. ReinMax showed less variation, but even its standard deviation exceeds the 0.77 percentage point gap between means. With [five runs](https://arxiv.org/pdf/2304.08612v3#page=16) I’d hesitate to call a winner.

**Which temperature would I try first?** I’d start at $\tau=1$. In the [MNIST-VAE experiments](https://arxiv.org/pdf/2304.08612v3#page=10), ReinMax and ST worked better with $\tau\geq 1$, while STGS preferred $\tau\leq 1$. If you’re switching from STGS, tune the temperature again.

## When would I try ReinMax?

The point I keep coming back to is $p=0.45$. Training can look perfectly stable while the network still makes a choice we know is worse almost half the time. That’s when I’d compare ST with ReinMax and leave the forward pass alone.

There are limits. For a general loss function, ReinMax can still be biased. And if all we get is a scalar reward from an external system, with no derivative with respect to its input, we have no slopes to average.
