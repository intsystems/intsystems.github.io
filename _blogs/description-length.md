---
edit: true
title: "How Many Bits Does It Take to Teach a Neural Network?"
lang: en
date: 2026-12-21
read_time: 13
authors:
  - Mark Ikonnikov
summary: "How Blier and Ollivier compare weight compression, variational codes, and prequential learning on MNIST and CIFAR-10, and what the random-label control tells us about generalization."
tags:
  - bmm
  - Minimum Description Length
  - Prequential Coding
  - Deep Learning
cover: /images/blog/description-length/prequential-protocol.png
---

**Based on Léonard Blier and Yann Ollivier, “The Description Length of Deep Learning Models,” NeurIPS 2018.** [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2018/hash/3b712de48137572f3849aabd5666a4e3-Abstract.html) · [Full paper with appendices](https://arxiv.org/abs/1802.07044)

You and I have the same 60,000 MNIST training images in the same order. Only I have the labels. If I assign equal probability to all ten digits, each label costs $$\log_2 10 \approx 3.32$$ bits. For 60,000 labels, that comes to about **199 kbit**. Blier and Ollivier get that down to **4.10 kbit** with a neural network and a training procedure we both know. The network reaches 99.5% test accuracy, a separate measurement from the length of the message.

A million 32-bit weights alone cost 32 Mbit. So how can a large network help send a message measured in kilobits? The receiver decodes a few labels, trains on them, and uses the resulting predictor to decode the next batch. Each batch gives the receiver more examples to learn from.

![The decoder starts with a uniformly coded block, trains on decoded labels, then uses the resulting predictor to decode the next block.](/images/blog/description-length/prequential-protocol.png)

*Figure 1. The blockwise protocol in Algorithm 2. The sender follows the same sequence of fits using the labels the receiver has already decoded.*

The paper sets out to explain a tension. Deep networks have enough parameters to memorize arbitrary labels, yet often do well on unseen images. A count of their weights says little about which of those things happened. Minimum description length (MDL) poses a more concrete test. If the receiver already has the images, can a model and a coding strategy make the true labels cheaper to send? The paper tries several ways to pay for the model, then repeats the experiment with random labels to see what the measurement picks up. [Paper, §1](https://arxiv.org/pdf/1802.07044#page=1)

## What exactly are we sending?

The message has to recover the **entire sequence of training labels** $$y_{1:n}$$, given the ordered inputs $$x_{1:n}$$. An uncertain prediction must still let the receiver recover the correct label. The code just spends more bits on that label if the model gave it little probability.

Suppose we have already agreed on a predictive distribution $$p(y\mid x)$$. The summed log-loss gives the ideal codelength in bits.

$$
L_p(y_{1:n}\mid x_{1:n})
= -\log_2 \prod_{i=1}^{n}p(y_i\mid x_i)
= -\sum_{i=1}^{n}\log_2 p(y_i\mid x_i).
$$

Consider a true label that one model assigns probability $$0.9$$ and another assigns $$0.4$$. The models can both pick the correct digit if those are their highest probabilities. The first spends about $$0.15$$ bits on it, while the second spends about $$1.32$$ bits.

For a fixed input sequence, the product is a probability distribution over complete label sequences. Rounding each ideal sequence length up gives integer lengths that satisfy Kraft’s inequality, so a prefix code exists with less than one bit of rounding overhead for the entire sequence. In the uniform code, each of $$K$$ labels has probability $$1/K$$, giving $$n\log_2 K$$ bits. Both datasets have ten classes. [Paper, Proposition 1 and §§2.2–2.3](https://arxiv.org/pdf/1802.07044#page=3)

All this works for the one dataset on Alice’s desk. No assumption about where its labels came from is needed to write down a code. To make an average-case claim, the paper introduces a joint distribution $$q(X,Y)$$. The expected conditional codelength is at least $$H_q(Y\mid X)$$. Relative to an ideal label-only code, the saving per label satisfies

$$
H_q(Y)-\mathbb E_q[L(Y\mid X)] \leq I_q(X;Y).
$$

With uniformly distributed labels, the label-only baseline is exactly $$\log_2 K$$ bits. If the classes are imbalanced, a code can beat the uniform baseline simply by learning the class frequencies. To isolate the benefit of seeing the images, compare with the marginal entropy $$H_q(Y)$$. [Paper, §§2.1–2.4](https://arxiv.org/pdf/1802.07044#page=3)

## What if we send the network first?

The most direct solution is a **two-part code**. Send the trained parameters, then code the labels using the shared network.

$$
L_{\mathrm{two\text{-}part}}=L_{\mathrm{param}}(\theta)+L_{p_\theta}(y_{1:n}\mid x_{1:n}).
$$

A million float32 weights cost about 193 times as much as the uniform CIFAR-10 label code, before sending a single label. Section 3.2 looks at several ways to reduce that first bill. Pruning and quantization can cut the cost of storing the weights. A different approach restricts training to a random affine subspace. Given a shared seed, both parties reconstruct the same starting point $$\theta_0$$ and projection $$A$$. The sender can describe a full parameter vector $$\theta_0+A\phi$$ by sending only the coordinates $$\phi$$.

That helps explain the small *parameter* entries for the random-subspace models. Appendix B uses 290 coordinates for LeNet on MNIST and 2,900 for CIFAR-10. At 32 bits per coordinate, the model costs are 9.28 and 92.8 kbit, respectively. The CIFAR-10 figure looks attractive against the 166 kbit uniform code, but the model reached 70% test accuracy and the paper could not recover the training log-loss needed to finish the calculation. Figure 2 marks these weight-only figures as lower bounds. [Paper, §3.2, Table 1, and Appendix B](https://arxiv.org/pdf/1802.07044#page=5)

![Log-scale comparison of CIFAR-10 codelengths. The lower bounds are 428,000 kbit for float32 weights, 14,000 for compressed weights, and 92.8 for subspace weights. The measured uniform and prequential label codes are 166 and 45.3 kbit.](/images/blog/description-length/cifar-weight-costs.png)

*Figure 2. CIFAR-10 values from Table 1. Triangles mark parameter-only lower bounds. Dots show full label codes. The paper’s float32 result uses a larger network than the illustrative million-parameter calculation above.*

### Paying for precision with a variational code

Both parties know the prior $$\alpha$$ over weights and agree on how to fit a distribution $$\beta$$ from the full training data. The sender has the labels and can fit $$\beta$$ right away. The receiver has the inputs and can only fit it once the labels have arrived. Bits-back coding uses the prior and the predictor to bridge that gap.

![Sender: use one seed bit to draw weights from the fitted distribution, then write three bits for the labels and two for the weights. Receiver: read the weights using the prior, decode the labels, then rebuild the fitted distribution and recover the seed bit.](/images/blog/description-length/bits-back-example.png)

*Figure 3. An idealized bits-back example for one weight draw. Both sides know the inputs, the prior, and the same fitting procedure.*

Suppose the chosen weights have probability $$1/2$$ under $$\beta$$ and $$1/4$$ under $$\alpha$$, and they assign probability $$1/8$$ to the observed labels. In a stack-like code, the sender takes one bit from an existing buffer to draw the weights, then writes three bits for the labels and two for the weights. The receiver reads in reverse order. First the prior lets them recover the weights. Then the predictor lets them recover the labels. Now they can fit the same $$\beta$$ and re-encode the weights under it, restoring exactly the bit the sender took. The message has grown by $$3+2-1=4$$ bits. These are ideal lengths for a single draw.

Averaging the weight charge and the recovered bits over draws from $$\beta$$ gives the KL term. The expected total is

$$
L_{\mathrm{var}}(\beta)
= \mathrm{KL}_2(\beta\Vert\alpha) + \mathbb{E}_{\theta\sim\beta}[L_{p_\theta}(y_{1:n}\mid x_{1:n})],
$$

where the subscript $$2$$ means the KL divergence is measured in bits. The first term is the net cost of specifying weights this way. The second pays for the labels under the sampled weights. Blier and Ollivier use an isotropic Gaussian prior and a Gaussian $$\beta$$ with a learned diagonal covariance. The reported test accuracies are for a draw from $$\beta$$, mirroring the predictor used to code the labels. [Paper, §3.3 and Appendix C](https://arxiv.org/pdf/1802.07044#page=5)

There is a useful identity behind this comparison. With $$D=(x_{1:n},y_{1:n})$$, write $$\pi_D$$ for the exact Bayesian posterior under the same prior and likelihood, and $$L_{\mathrm{Bayes}}$$ for the negative log of the marginal likelihood of the labels. The exact Bayesian code averages over weights before taking the log.

$$
L_{\mathrm{Bayes}}
=-\log_2 \int p_\theta(y_{1:n}\mid x_{1:n})\,\alpha(\theta)\,d\theta.
$$

Bayes’ rule gives the gap between the variational and Bayesian lengths.

$$
L_{\mathrm{var}}(\beta)
= L_{\mathrm{Bayes}} + \mathrm{KL}_2(\beta\Vert\pi_D).
$$

The variational length equals the Bayesian length when $$\beta$$ is the exact posterior. To see the order of the KL arguments, substitute the posterior proportional to the prior times the label likelihood into the logarithm in $$\mathrm{KL}_2(\beta\Vert\pi_D)$$. Equation (4.1) in the paper prints them in reverse. A long variational code could reflect a poor posterior approximation, an optimization problem, or a long exact Bayesian code. The experiments leave that question open. [Paper, §§3.3 and 4](https://arxiv.org/pdf/1802.07044)

## Prequential coding along the training curve

Start with a small block of uniformly coded labels. Once the receiver has decoded it, we can both train the same predictor on those image–label pairs. I use that predictor to encode the next block and the receiver uses it to decode the block. Only then can those labels enter the training set.

In the one-label-at-a-time version, the predictive probabilities form a joint distribution.

$$
p_{\mathrm{preq}}(y_{1:n}\mid x_{1:n})
=\prod_{i=1}^{n}p(y_i\mid x_{1:i},y_{1:i-1}).
$$

Each factor sums to one over the next label given the already decoded labels. Summing from the last label backwards shows that the whole product is normalized. The code is therefore the same log-probability code as before, with a predictor that learns as the message arrives.

If the block boundaries are $$0<t_1<\cdots<t_S=n$$, let $$\hat\theta_{t_s}$$ denote the parameters obtained by training on the first $$t_s$$ examples. Then

$$
L_{\mathrm{preq}}
= t_1\log_2 K
-\sum_{s=1}^{S-1}\sum_{i=t_s+1}^{t_{s+1}}
\log_2 p_{\hat\theta_{t_s}}(y_i\mid x_i).
$$

The uniform block is counted once, following Algorithm 2. The recipe works because both sides can reproduce each fitted predictor from the decoded prefix. That requires a shared training algorithm, model architecture, block schedule, and reproducible randomness. Any of these that must be sent belongs in the message budget. [Paper, §3.4 and Algorithm 2](https://arxiv.org/pdf/1802.07044)

Here is a small example. With two classes, the first two labels cost two bits. If the predictor trained on them assigns probability $$0.75$$ to each of the next two correct labels, coding those two labels costs about $$0.83$$ bits. The ideal total is $$2.83$$ bits against four for the uniform code. If the early predictor had assigned each of those labels probability $$0.1$$, the second block alone would have cost about $$6.64$$ bits. The same mechanism that rewards learning quickly makes early overconfidence expensive. The paper also compares the prequential length with the training-set log-loss of the final model. The gap indicates how many bits the code can save if the receiver already has the fitted predictor.

### Same architecture, different training recipe

On MNIST, the authors compare a uniform predictor, a small MLP, and a VGG-like network with eight convolutional layers. On CIFAR-10 they test an MLP, a shallow network, a small CNN, and two versions of a 13-layer VGG-like network. VGGa and VGGb share the same layer architecture. VGGb adds batch normalization and data augmentation. Both use dropout, and Appendix D reports training with Adam. The code changes substantially with the training recipe even when the underlying convolutional layers are the same.

The upper-left panel shows the price of the next block given the data decoded so far. The upper-right panel adds those prices over the run and subtracts what a uniform encoder would have paid. The lower panels show next-block accuracy and the cumulative compression ratio. VGGb finishes with the largest saving. VGGa can have reasonably cheap late blocks and still finish much closer to the uniform baseline because of its expensive start. [Paper, §3.4, Figure 2, and Appendix D](https://arxiv.org/pdf/1802.07044#page=8)

![Four CIFAR-10 panels compare the next-block cost and accuracy, cumulative gap to uniform, and compression ratio across five predictors. VGGb finishes furthest below uniform on cumulative cost.](/images/blog/description-length/cifar-learning-curves.png)

*Figure 4. In the upper-left panel, crossing below the dotted line means the next block is cheaper than uniform. In the upper-right panel, it means the entire prefix is cheaper.* [Original Figure 2, Blier and Ollivier (2018)](https://arxiv.org/pdf/1802.07044v5#page=8)

## Where the savings come from

The numbers below come from Table 2. They are the lengths for the training labels, in kilobits, with the input images already available. **Switch** changes the predictor between blocks. **Self-switch** keeps the same architecture and chooses how long to train it for each block.

| Code | MNIST | CIFAR-10 |
| :-- | --: | --: |
| Uniform | 199 | 166 |
| Variational | 24.1 | 89.0 |
| Prequential | 4.10 | 45.3 |
| Switch | **4.05** | **34.6** |
| Self-switch | **4.05** | 34.9 |

The prequential models reach 99.5% test accuracy on MNIST and 93.3% on CIFAR-10. Table 1 of the paper reports a different MNIST variational result, 22.2 kbit. The table here uses Table 2 throughout. In that table the variational models reach 95.5% and 61.6% test accuracy, respectively. The authors selected configurations by codelength, so these accuracies describe the predictors used in the coding comparison. [Paper, Tables 1–2](https://arxiv.org/pdf/1802.07044)

![Percent of the uniform label code needed by prequential and switch coding. MNIST: 2.1% and 2.0%. CIFAR-10: 27.3% and 20.8%.](/images/blog/description-length/label-codelengths.png)

*Figure 5. Label codelength as a percentage of the uniform baseline. Percentages are calculated from the rounded lengths in Table 2 of the paper. Lower is shorter.*

### Why switching helps on CIFAR-10

A network that eventually predicts well can struggle when it has seen only a handful of labels. On CIFAR-10, the paper’s VGG-like model with augmentation and batch normalization starts beating the uniform code on individual blocks well before its cumulative length falls below the baseline. The better late predictions have to make up the bits already spent. The paper calls this the *catch-up phenomenon*. On the VGGb run, the current block gets cheaper than uniform after roughly 1,000 examples, while it takes roughly 5,000 to bring the cumulative ratio below one.

A **switch code** lets the sender pick a prediction strategy for each stretch of the message. A strategy may be uniform, come from a small network, or use a larger one trained on the available labels. The sender pays for communicating the schedule as well as the labels. If $$\pi(s)$$ is the agreed probability assigned to schedule $$s$$ and $$p_s$$ is its prequential distribution, the ideal bill is

$$
L_{\mathrm{switch}}(s)
= -\log_2 \pi(s)-\log_2 p_s(y_{1:n}\mid x_{1:n}).
$$

A switch is worthwhile when the improvement in label coding pays for the schedule. In **self-switching**, the candidates are checkpoints at different stopping times for the same architecture. Both sides can reconstruct the chosen checkpoint from the prefix they share. For each block, the authors record the next-block loss at different checkpoints, then encode the chosen epoch count along with the labels. It is legitimate for the sender to look at those labels when choosing the schedule. The decoder learns that choice from the schedule bits, which are charged to the code.

![Four CIFAR-10 panels compare the shallow network and VGGb with and without self-switching. In the upper-right panel, self-switching reduces the early positive gap to uniform.](/images/blog/description-length/cifar-self-switch.png)

*Figure 6. Dashed lines use self-switching. In the upper-right panel, the zero line represents the uniform code.* [Original Figure 3, Blier and Ollivier (2018)](https://arxiv.org/pdf/1802.07044v5#page=16)

On CIFAR-10, switching saves **10.7 kbit** relative to the ordinary prequential code, using the displayed values. Self-switching comes within **0.3 kbit** of the full switch result. On MNIST the difference is much smaller. The reported final test accuracies are identical across the three schedules on each dataset. The message lengths capture the cost of the predictions made along the way. [Paper, Figure 2 and Appendix E](https://arxiv.org/pdf/1802.07044)

## A control: random labels

Give each image a label drawn independently and uniformly from the ten classes. A network can memorize these answers, but the receiver still needs to learn **which answers it was given**. The images are shared. They give no clue about the draw.

There are $$K^n$$ equally likely sequences. On a fixed reference machine, at most $$2^m-1$$ programs have fewer than $$m$$ bits, and each can recover at most one sequence from the shared inputs. Only a small fraction of the sequences therefore admit a substantially shorter code. The paper’s bound makes this precise. With probability at least $$1-2^{-\delta}$$, recovering the labels costs at least $$n\log_2 K-\delta-1$$ bits, regardless of the architecture used to memorize them.

Figure 7 follows a variationally trained MLP with three hidden layers of 200 units on MNIST. With true labels, the total drops well below the uniform cost and the weight term remains appreciable. With independent random labels, the total settles near the uniform cost and the weight term becomes small in this run. The same kind of network can memorize random labels with ordinary training. Figure 7 measures what happens under the variational coding objective. [Paper, §1, Figure 1, and Appendix A](https://arxiv.org/pdf/1802.07044#page=2)

![Variational bits per label across epochs for true and random MNIST labels. The true-label total drops far below the uniform baseline, and the random-label total settles near it. Dashed curves show weight costs.](/images/blog/description-length/mnist-random-labels.png)

*Figure 7. The solid curves include both labels and weights. Dashed curves isolate the KL contribution of the weights.* [Original Figure 1, Blier and Ollivier (2018)](https://arxiv.org/pdf/1802.07044v5#page=2)

## Why the variational gap was surprising

The scale of the gap surprised the authors. For a regular identifiable $$d$$-parameter model, data generated by that model, and suitable estimators and priors, the classical leading terms for two-part, exact Bayesian, and suitable prequential codes match. The entropy cost grows as $$nH(Y\mid X)$$, and estimating the parameters adds a term of order $$(d/2)\log_2 n$$. The paper’s deep networks were trained on finite prefixes using regularization, dropout, and early stopping. Those conditions are far from the classical setting. [Paper, §4](https://arxiv.org/pdf/1802.07044#page=8)

The variational gap leaves a specific question unresolved. Is the approximate posterior too restrictive, is it hard to optimize even within that family, or would the exact Bayesian code for the models and priors they chose still be long? The authors tried several prior settings with similar results. That narrows the empirical story, but the exact Bayesian codelength was not computed. The strongest comparison the experiment supports is between the variational codes they evaluated and the shorter prequential codes they obtained. [Paper, §§4–5](https://arxiv.org/pdf/1802.07044#page=9)

## What the comparison tells us

Two predictors can reach the same final test accuracy and spend different numbers of bits getting there. [Figure 4](#same-architecture-different-training-recipe) shows how that happens. When the next block first becomes cheaper than uniform in the upper-left panel, the cumulative cost in the upper-right panel can still be above uniform. The expensive early blocks have already been sent. A predictor that gives reliable probabilities earlier can save bits over many blocks, even if another predictor eventually catches up in accuracy.

That is what a prequential code adds to a test score. It measures the predictions made throughout training. The price is computation: the receiver may have to fit the predictor repeatedly, and the measured length depends on the example order, block boundaries, and training procedure.

## References

- Léonard Blier and Yann Ollivier. *The Description Length of Deep Learning Models*. NeurIPS 2018. [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2018/hash/3b712de48137572f3849aabd5666a4e3-Abstract.html) · [Full paper](https://arxiv.org/abs/1802.07044).
- A. P. Dawid. *Present Position and Potential Developments: Some Personal Views: Statistical Theory: The Prequential Approach*. Journal of the Royal Statistical Society, Series A, 1984. [DOI](https://doi.org/10.2307/2981683).
- Tim van Erven, Peter Grünwald, and Steven de Rooij. *Catching Up Faster by Switching Sooner: A Predictive Approach to Adaptive Estimation with an Application to the AIC–BIC Dilemma*. Journal of the Royal Statistical Society, Series B, 2012. [Preprint](https://arxiv.org/abs/0807.1005).
