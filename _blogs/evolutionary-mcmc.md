---
edit: true
title: "How XOR Helps Markov Chains Move Between Modes"
lang: en
date: 2026-12-15
read_time: 10
authors:
  - Alexander Udeneev
summary: "Which bits should a sampler flip together? In evolutionary MCMC, two chains can use their differences to suggest a move for a third."
tags:
  - bmm
  - Bayesian inference
  - MCMC
cover: /images/blog/evolutionary-mcmc/cover.png
---

Suppose two diseases could explain the same symptoms. The patient might have either one, both, or neither. We can encode each hypothesis as a bit string $b$, with a one for each disease present and a zero for each disease absent. For example, $10$ means that the patient has only the first disease. With 20 diseases, we already have over a million possible combinations.

How likely is the first disease given the symptoms? Every hypothesis whose first bit is one contributes to that probability. Markov chain Monte Carlo (MCMC) lets us estimate it from a sample. At each step, the algorithm proposes a hypothesis and either accepts it or keeps the current one. Over a long run, the fraction of states with a one in the first bit approaches the probability we want. If we see a one in 700 of 1,000 states, our estimate is 70%.

Now suppose that either disease alone explains the symptoms well, while $00$ and $11$ are both unlikely. Any path from $10$ to $01$ that changes one bit at a time has to pass through one of those unlikely states. The sampler rarely accepts the first step. If the chain spends most of the run at $10$, we may badly overestimate the probability of the first disease.

![A one-bit path from 10 to 01 goes through 00 or 11. Flipping both bits connects the two likely states directly.]({{ site.baseurl_root }}/images/blog/evolutionary-mcmc/diagnoses.png)

Here the solution is to flip both bits at once. But how do we pick the right bits out of dozens? In [a 2003 paper](https://cdn.aaai.org/ICML/2003/ICML03-096.pdf), Malcolm Strens proposed using XOR. If several chains have found different explanations for the same symptoms, the differences between them can tell us which bits to change together.

## How a population proposes a move

Let $x$ denote the observed symptoms. Before we see them, a combination of diseases $b$ has prior probability $P(b)$. The likelihood $P(x\mid b)$ tells us how probable these symptoms are under that hypothesis. Bayes' rule gives us the **posterior probability**

$$
\pi(b) = P(b\mid x) = \frac{P(x\mid b)P(b)}{P(x)},
\qquad P(x) = \sum_b P(x\mid b)P(b).
$$

Computing $P(x)$ directly would require going through every hypothesis. Fortunately, it cancels when we take the ratio of two posterior probabilities. All we need is the **unnormalized weight** $\widetilde{\pi}(b)=P(x\mid b)P(b)$.

Start $N$ chains at random hypotheses and let $b_i$ be the current state of chain $i$. We treat the entire population $\beta=(b_1,\ldots,b_N)$ as the state of a single Markov chain. What distribution should we target so that each chain samples from $\pi$ at equilibrium? Take the product $\Phi(\beta)=\prod_{i=1}^{N}\pi(b_i)$ and sum over all chains except $i$.

$$
\sum_{(b_j)_{j\ne i}} \Phi(\beta)
= \pi(b_i) \prod_{j\ne i}
\underbrace{\left(\sum_{b_j}\pi(b_j)\right)}_{=1}
= \pi(b_i).
$$

At each step, we choose a **proposal operator** according to a fixed set of probabilities. It determines which chains to select and how to construct their candidate states. Write $q(\beta^{\prime}\mid\beta)$ for the probability of proposing population $\beta^{\prime}$ from $\beta$. A proposal is symmetric if we are just as likely to propose the reverse move, so $q(\beta^{\prime}\mid\beta)=q(\beta\mid\beta^{\prime})$.

For symmetric proposals the Metropolis rule preserves $\Phi$. If we propose to update just one chain, all other factors cancel. We accept its candidate $b_i^{\prime}$ with probability

$$
\alpha(\beta,\beta') =
\min\left(1,\frac{\Phi(\beta')}{\Phi(\beta)}\right)
= \min\left(1,\frac{\widetilde{\pi}(b_i')}{\widetilde{\pi}(b_i)}\right).
$$

A candidate with at least as much weight as the current state is always accepted. If its weight is one fifth as large, we accept it with probability $1/5$. A rejection leaves the entire population unchanged.

After each step, we pick a chain uniformly at random from the whole population and record its current state. Early samples reflect the starting hypotheses. At equilibrium each recorded state has distribution $\pi$, as the sum above shows, though consecutive observations can still be correlated. The longer the chains spend in one region, the harder it is to estimate probabilities from a short run.

## Mutation and crossover

Genetic algorithms use mutation and crossover to search for an optimum. In MCMC, we use them to propose candidates for the Metropolis test.

**Mutation.** Choose one chain uniformly and flip each bit independently with probability $\rho$. Flipping the third bit of $0011$, for example, gives $0001$. Flipping the same bits again restores the original string and is just as likely, so the proposal is symmetric. When $\rho$ is small, flipping several specific bits at once is rare.

**Crossover.** Choose two distinct chains $i$ and $j$ uniformly, then swap their bits at each position independently with probability $1/2$. Swapping the last two bits of $0011$ and $1100$ gives $0000$ and $1111$. Repeating the same swaps is equally likely and restores the original pair. We accept or reject the two candidates together, using the product of their weights.

$$
\alpha(\beta,\beta') = \min\left(1,
\frac{\widetilde{\pi}(b_i')\,\widetilde{\pi}(b_j')}
     {\widetilde{\pi}(b_i)\,\widetilde{\pi}(b_j)}\right).
$$

## Building a proposal with XOR

Crossover chooses each swap independently. Strens suggested transferring all the differences between two hypotheses to a third in one move. Choose three distinct chains $i,j,k$ uniformly at random. Use $b_j$ and $b_k$ to form a mask $d$, then apply it to $b_i$ to propose a candidate.

$$
d = b_j \oplus b_k, \qquad b_i' = b_i \oplus d.
$$

![The strings 000101 and 111101 give the mask 111000. Applying it to 000010 yields 111010.]({{ site.baseurl_root }}/images/blog/evolutionary-mcmc/xor-mask.png)

The candidate differs from $b_i$ exactly where $b_j$ and $b_k$ differ, so $b_i^{\prime}\oplus b_i=b_j\oplus b_k$. In the diagram, the mask $111\,000$ changes the first three bits and leaves the rest intact.

Since $b_j$ and $b_k$ stay in place, choosing the same triple again gives the same mask. Applying it to the candidate recovers the original state.

$$
b_i' \oplus d = (b_i \oplus d) \oplus d
= b_i \oplus (d \oplus d) = b_i.
$$

With uniform selection of triples, the XOR proposal is symmetric.

## An example with two modes

Consider six-bit strings whose weight depends only on the first three bits. Strings starting with $000$ or $111$ have weight 1 and form two regions of high probability, or **modes**. All other strings have weight 0.02.

By symmetry, the first bit is one with probability $1/2$. If every sampled string starts with $000$, our estimate will be zero. The blue arrows below show why it can be hard to leave that mode.

![The path from 000 to 111 through 100 and 110 visits two states of weight 0.02. XOR can move directly between the endpoints of weight 1.]({{ site.baseurl_root }}/images/blog/evolutionary-mcmc/between-modes.png)

Mutation is equally likely to propose $000 \to 100$ and its reverse, but we accept the first move only 2% of the time and the reverse move every time. The proposal is symmetric even though the acceptance probabilities differ.

Suppose we have selected $000\,010$ for an update, as in the mask diagram. The other three chains hold $000\,101$, $111\,101$ and $010\,101$. Of the three possible pairs, exactly one produces the mask we need.

$$
000\,101 \oplus 111\,101 = 111\,000.
$$

Applying it gives $111\,010$, the jump shown in green. The weight stays the same, so the sampler always accepts this proposal.

For this chain and this population, the chance of reaching the other mode in a single XOR step is **1 in 3**. Mutation has to flip all three leading bits, while the last three can do anything. At $\rho=0.05$, the probability is $\rho^3=1/8000$, or **1 in 8,000**. XOR has such an advantage here because the population has already found both modes.

## Does XOR improve the estimates?

What happens if we start with random hypotheses? Strens generated 40 synthetic problems using QMR-DT, a two-layer Bayesian network that links diseases to observable findings. Each problem asks for the probability of each of 20 diseases given 80 findings. With 20 diseases, it is still feasible to enumerate all $2^{20}$ combinations and compute the exact answers for comparison.

Let $b[\ell]$ be the bit for disease $\ell$. We estimate its posterior probability $\mu_\ell=P(b[\ell]=1\mid x)$ by the fraction $\widehat{\mu}_\ell$ of recorded states with a one in that position.

### What the error measures

Collect the exact probabilities in a vector $\mu$ and the estimates in $\widehat{\mu}$. For positive probabilities and estimates, the paper measures error as

$$
E(\mu,\widehat{\mu}) = \sum_{\ell=1}^{20}
(\mu_\ell-\widehat{\mu}_\ell)
\log_2\frac{\mu_\ell}{\widehat{\mu}_\ell}.
$$

Lower is better. The logarithm makes a one-percentage-point error more costly when we estimate 2% instead of 1% than when we estimate 51% instead of 50%. If a disease never appears in the sample, its estimated probability is zero. The paper does not specify how it handles the logarithm in that case.

The error can also miss something important. Consider these two distributions over the four hypotheses from our opening example.

| Hypothesis | 00 | 10 | 01 | 11 |
|:--|--:|--:|--:|--:|
| Model probability | 0.1 | 0.4 | 0.4 | 0.1 |
| Sample frequency | 0.4 | 0.1 | 0.1 | 0.4 |

Each disease has probability $1/2$ in both rows, so $E=0$. Yet the diseases occur together four times as often in the sample as the model predicts.

### Comparing samplers on a fixed budget

If every chain has a zero in the first bit, both crossover and XOR will keep it there. Mutation can propose any string when $0 < \rho < 1$. That is why the paper compares mutation alone with two mixtures that retain mutation.

The sampler already knows the weights of the current states. Each new candidate costs one weight evaluation, so crossover costs twice as much per proposal as the other operators.

| Operator | New weight evaluations |
|:--|--:|
| Mutation | 1 |
| Crossover | 2 |
| XOR | 1 |

To split the evaluation budget equally between operators, the sampler makes two mutation proposals per crossover on average. In the XOR mixture, each operator gets half the proposals. The table gives the selection probabilities from [Table 1](https://cdn.aaai.org/ICML/2003/ICML03-096.pdf#page=5) and approximate mean errors read from Figure 2.

| Sampler | Mutation | Crossover | XOR | Mean error at 1,024 evaluations |
|:--|--:|--:|--:|--:|
| Mutation alone | 1 | 0 | 0 | 4.74 |
| Mutation + crossover | 2/3 | 1/3 | 0 | 7.42 |
| Mutation + XOR | 1/2 | 0 | 1/2 | **2.96** |

![At 1,024 weight evaluations the XOR mixture has the lowest mean error. All three curves fall as the evaluation budget grows.]({{ site.baseurl_root }}/images/blog/evolutionary-mcmc/sampling-error.png)

*Each point is a mean over 40 problems. The bars show standard errors of the mean. The horizontal axis is logarithmic. Values are approximate, reconstructed from [Figure 2](https://cdn.aaai.org/ICML/2003/ICML03-096.pdf#page=6).*

After 1,024 weight evaluations, adding XOR **reduced mean error by 38%** relative to mutation alone. Adding crossover increased the error. Strens suggests that the benefit of exchanging bits did not justify the cost of evaluating two candidates at once.

## Run length and population size

Over longer runs, the errors for mutation alone and mutation with XOR draw closer. Strens suggests that by then both populations have had time to explore the main regions of high probability.

![On logarithmic axes, the mutation and XOR curves nearly coincide after about ten thousand evaluations. The dotted line shows enumeration in random order.]({{ site.baseurl_root }}/images/blog/evolutionary-mcmc/long-run.png)

*Both axes are logarithmic. Enumeration visits each state once in random order and reaches zero error after $2^{20}$ evaluations. Zero lies outside the logarithmic scale. Curves reconstructed approximately from [Figure 3](https://cdn.aaai.org/ICML/2003/ICML03-096.pdf#page=7).*

How many chains should share the budget? A larger population gives us more pairs to build masks from, but each chain gets fewer chances to move. With mutation and XOR, 1,200 proposals give each chain 100 update attempts on average when $N=12$, and only 12.5 when $N=96$.

![Mean errors for 3, 6, 12, 24, 48 and 96 chains are approximately 1.09, 0.73, 0.43, 0.56, 1.36 and 3.16, respectively.]({{ site.baseurl_root }}/images/blog/evolutionary-mcmc/population-size.png)

*In a separate experiment, Strens varied the population size for the XOR mixture. The bars show approximate errors at 2,048 evaluations, reconstructed from [Figure 4](https://cdn.aaai.org/ICML/2003/ICML03-096.pdf#page=7).*

At 2,048 evaluations, **12 chains** gave the lowest error of the six sizes tested. Beyond roughly 10,000 evaluations the differences between population sizes shrank.

## An example with eight queens

In the diagnostic problems we wanted to estimate probabilities. What if we only need one optimal solution? With **simulated annealing**, we gradually shift probability toward better configurations as the search progresses.

Place eight queens on an $8\times 8$ board so that no two share a row, column or diagonal. Let $H(b)$ count the pairs of queens that attack each other in configuration $b$. We want $H(b)=0$.

Every solution has one queen per column, so we only have to record each queen's row. Number the rows from 0 to 7, starting at the top. Reading the columns from left to right, the queens below occupy rows 7, 3, 0, 2, 5, 1, 6 and 4. Writing each row number in three bits gives the 24-bit string $b$ shown along the bottom of the board.

![A solution with no conflicting pairs. The eight column codes are 111, 011, 000, 010, 101, 001, 110 and 100.]({{ site.baseurl_root }}/images/blog/evolutionary-mcmc/eight-queens.png)

An XOR proposal chooses three distinct chains and constructs $b_i^{\prime}=b_i\oplus(b_j\oplus b_k)$. One move can reposition several queens. At temperature $T>0$, we use the target distribution

$$
\pi_T(b) \propto \exp\left(-\frac{H(b)}{T}\right).
$$

The Metropolis rule accepts a move that adds one conflict with probability $e^{-1/T}$. At $T=1$ that is about 37%. At $T=0.25$ it is only 1.8%. Early in the search, temporarily accepting more conflicts can help the sampler escape a local minimum. As the temperature falls, such moves become rare.

Strens lowered the temperature linearly from 1 to 0 over $2^{16}$ steps. With 24 chains, **all three samplers found a solution in over 99% of runs**. XOR had no clear advantage here.

## When does XOR help?

Think back to the two diagnoses. The pair $10$ and $01$ gives the mask $11$, which lets a third chain switch between the two explanations in one step. Mutation helps discover new hypotheses. XOR lets other chains use the differences between hypotheses the population has already found. In the diagnostic experiment, sharing those differences cut the mean error by 38% at 1,024 evaluations. Once mutation alone had time to explore the likely explanations, most of that advantage disappeared.

---

M. J. A. Strens. [Evolutionary MCMC Sampling and Optimization in Discrete Spaces](https://cdn.aaai.org/ICML/2003/ICML03-096.pdf). ICML 2003, pp. 736–743.

[Russian version (PDF)](https://github.com/intsystems/BMM/blob/main-26-27/student_talks/sem_1/week_2_evolutionary_mcmc/blogpost/blogpost.pdf) · [BMM seminar slides](https://github.com/intsystems/BMM/blob/main-26-27/student_talks/sem_1/week_2_evolutionary_mcmc/evolutionary_mcmc_presentation.pdf)
