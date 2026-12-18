---
edit: true
title: "From Entropy to Epiplexity: What Can a Computationally Bounded Learner Extract from Data?"
lang: en
date: 2026-12-17
read_time: 16
authors:
  - Alexey Kravatskiy
summary: "We review epiplexity, a measure of how much structure in data is accessible to a learner with limited compute, and explain how to estimate it in practice."
tags:
  - Epiplexity
  - Information Theory
  - Prequential Coding
  - Requential Coding
  - BMM
cover: /images/blog/epiplexity/fig1.png
---

## Abstract

This post reviews [*From Entropy to Epiplexity: Rethinking Information for Computationally Bounded Intelligence*](https://arxiv.org/abs/2601.03220v2) by Marc Finzi, Shikai Qiu, Yiding Jiang, Pavel Izmailov, J. Zico Kolter and Andrew Gordon Wilson. A deterministic transformation can expose new patterns or make data harder to predict. Reordering the same records can change what a predictor learns. Fitting a distribution can require inferring a hidden state that the data generator already knows. Shannon entropy and Kolmogorov complexity leave the cost of these computations out. Finzi et al. define epiplexity as the length of the model description in the shortest two-part code for the model and the data that fits a time budget. The authors estimate model length from the gap between pre-update and final-model losses, or by coding the synthetic batches used to reconstruct a student. The resulting comparison can guide which data to select, reorder or generate for pretraining before a downstream task is specified.

## Choosing pretraining data under a compute budget

Pretraining data are usually chosen before we know every task a model will face. Compare two token streams: programs and randomly generated identifiers. A model trained on code can learn to track which variables are in scope and still find a new variable's name hard to guess. A stream of independent random identifiers can give high loss even once the model has learned the distribution of the symbols. Held-out loss measures how well the fitted model predicts new examples. By itself it omits what the predictor needed to learn to achieve that loss.

Which regularities a model can use also depends on how much computation it has. A simulation may have a short description, yet running it far enough to make a prediction may exceed the budget. Finzi et al. keep the budget explicit and count two costs: the bits to describe a predictor that can run in time, and the bits still needed to encode observations once the predictor is known. Separating the two gives a way to compare data on which a richer model pays off with data that mostly leave a larger cost per observation.

![Overview of structure, residual uncertainty and the role of computation](/images/blog/epiplexity/fig1.png)

*Left: simple rules, data with patterns a model can learn, and data that remain hard to predict. Top right: a short simulation can yield both patterns and apparent randomness. Bottom right: the authors’ motivation for studying transfer is that some of the patterns learned during pretraining may be reused on new tasks. Source: Finzi et al., [Fig. 1](https://arxiv.org/html/2601.03220v2#S1).*

All figures in this post are from Finzi et al. Their [experimental code](https://github.com/shikaiqiu/epiplexity) is public.

## A code for the model and a code for the data

To link prediction loss to a data code, consider sending one observation $$X$$ drawn from a discrete distribution $$q$$. If both sides know $$q$$, Shannon entropy gives the ideal average number of bits for the observation:

$$
H(X)=\mathbb E_{X\sim q}[-\log_2 q(X)].
$$

If both sides agree to use a model $$p$$ instead, the ideal average number of bits to transmit $$X$$ becomes $$\mathbb E_{X\sim q}[-\log_2 p(X)]$$. The ideal length for an outcome can be fractional. On a finite alphabet, taking the ceiling of $$-\log_2 p(x)$$ gives valid prefix-code lengths and adds less than one bit per observation, provided $$p(x)>0$$ wherever $$q(x)>0$$.

If the receiver starts without the model, its description costs bits too. A [two-part minimum description length (MDL) code](https://mitpress.mit.edu/9780262072816/the-minimum-description-length-principle/) sends the description of $$p$$ first and encodes the observation using $$p$$ second. Suppose one model takes 10 bits to describe and needs 100 bits for the data. A second takes 80 bits to describe and needs only 40 for the data. The first gives the shorter code, 110 bits instead of 120. An improvement in prediction is worth paying for when it saves more bits on the data than it costs to describe the new model.

[Kolmogorov complexity](https://doi.org/10.1007/978-0-387-49820-1) measures the length of the shortest self-delimiting program that prints one given string and halts. A short simulation can describe a long trajectory even if producing that trajectory takes too much time for a predictor. Finzi et al. add a runtime constraint to the two-part code: the program that describes the data must run within budget.

### Epiplexity and time-bounded entropy

In [Definitions 7–8](https://arxiv.org/pdf/2601.03220v2#page=10), Finzi et al. fix a prefix-free universal machine. For $$n$$-bit observations, let $$\mathcal P_T$$ contain the programs that perform both operations below within $$T(n)$$ steps per call:

- Given an observation $$x$$, evaluate its probability $$p_{\mathsf P}(x)$$.
- Given random bits, sample an observation from the same distribution $$p_{\mathsf P}$$.

The probabilities have exact finite binary expansions and sum to one. A simulator may be fast at generating an example from a hidden state. An admissible model also has to score an observed example, when the hidden state may be unknown. The masked-input experiment below shows why assigning probabilities can require a different computation.

Let $$X$$ now denote the observation or dataset whose information we want to measure. Choose the program that gives the shortest expected two-part code:

$$
\mathsf P^\star\in\operatorname*{arg\,min}_{\mathsf P\in\mathcal P_T}
\left\{|\mathsf P|+\mathbb E[-\log_2 p_{\mathsf P}(X)]\right\},
$$

breaking ties in favour of the shorter program. Once $$\mathsf P^\star$$ is chosen, write down its two costs:

$$
\begin{aligned}
S_T(X)&=|\mathsf P^\star| &&\text{(epiplexity)},\\
H_T(X)&=\mathbb E[-\log_2 p_{\mathsf P^\star}(X)]
&&\text{(time-bounded entropy)}.
\end{aligned}
$$

The minimisation is over the sum. In the 110-bit example, the model costs 10 bits and the data cost 100. The 40-bit data code belongs to a different model and cannot be paired with the 10-bit description. Enlarging the time budget cannot increase the minimum total, but it can change which program wins. Each part can therefore rise or fall on its own.

Uniform random bits can be handled by a short program, but the code still needs about one bit per observation bit. An alternating string with a random starting bit can also be handled by a short program. Once the receiver knows the rule and the length, a single bit specifies the whole string. The model descriptions are short in both cases. The difference is in the bits that still have to be sent.

Sometimes the receiver already has an input $$X$$ and needs only an output $$Y$$. The conditional two-part code minimises

$$
\lvert\mathsf P\rvert + \mathbb E\!\left[-\log_2 p_{\mathsf P}(Y\mid X)\right]
$$

over programs that receive $X$ in both modes. Its costs are $$S_T(Y\mid X)$$ and $$H_T(Y\mid X)$$. For predicting the state of a simulation, the receiver already has the initial state. The code need only describe a predictor and use it to encode the final state.

The experiments compare trained transformers within a budget measured in floating-point operations (FLOPs). Finzi et al. estimate model lengths from training losses or student codes and data lengths from held-out losses. The formal minimisation includes every program that meets the time bound. Applying the split to deterministic data makes the difference visible: the output may be completely determined by the input even when the trained predictor assigns it low probability.

## Predicting data from a short rule

When $$f$$ is deterministic, $$X$$ determines $$f(X)$$, so $$H(f(X))\le H(X)$$. For individual strings, $$K(f(x))\le K(x)+K(f)+O(1)$$ because a program can print $$x$$ and then apply $$f$$. The inequalities say how much information the transformation can leave in the output. They put no limit on the computation needed to use it.

A pseudorandom generator gives an example where that effort matters. It expands a uniform $$k$$-bit seed into an $$n$$-bit string with $$n>k$$. The seed contains enough information to reproduce the output, so the Shannon entropy of the output is at most $$k$$. Now suppose an efficient probability model assigns unusually short codes to samples from the generator. Any probability model can give such codes to only a small fraction of all $$n$$-bit strings. If generated strings fall in this fraction significantly more often than uniform strings, the model's probabilities can distinguish the two sources.

For a generator secure against polynomial-time tests with polynomial-size advice, this argument yields [Theorem 9 of Finzi et al.](https://arxiv.org/html/2601.03220v2#A1.SS1): the output has close to $$n$$ bits of time-bounded entropy and little epiplexity for polynomial-time predictors. In this example the extra coding cost goes into specifying the observed bits. It need not go into a more elaborate predictor. Large model costs are possible as well. If secure one-way functions exist, [Theorem 10](https://arxiv.org/html/2601.03220v2#A1.SS4) gives families of $$n$$-bit distributions with epiplexity at least on the order of $$\log n$$.

### Predicting three cellular automata

Finzi et al. train transformers to predict a ring of 64 binary cells after 48 updates. At each update, a cell's new value is determined by its current value and those of its two neighbours. The authors run 1,000 updates from a random row, give the resulting row to the model, and ask it to predict the row 48 updates later. For all three rules, the final row is a deterministic function of the given row, so its conditional Shannon entropy is zero.

![Original rollouts of Rules 15, 30 and 54](/images/blog/epiplexity/eca-spacetime.png)

*Three update rules applied to rings of binary cells. Each column in a panel is a cell position, and time runs downward. Source: Finzi et al., [Fig. 3, rollouts](https://arxiv.org/html/2601.03220v2#S5.SS1).*

![Estimated conditional model and data costs for Rules 15, 30 and 54](/images/blog/epiplexity/eca-rules-measurements.png)

*Each estimate encodes the final row given the initial row. Left: combined length. Centre: model bits. Right: data bits. Source: Finzi et al., [Fig. 3, measurements](https://arxiv.org/html/2601.03220v2#S5.SS1).*

- With Rule 15, each update copies and inverts the bit from the cell on its left. After 48 updates, the ring has simply shifted. The transformers learn the shift quickly, and both estimated costs are small.
- With Rule 30, the transformers leave almost one bit of data cost per output bit. Their estimated model cost stays near zero.
- With Rule 54, larger budgets reduce the data cost. The estimated model descriptions are longer than for Rules 15 and 30.

The three rules can all be simulated by short programs, but lead to different model and data costs for the trained transformers. Finzi et al. then keep the rule and the pairs of rows fixed and change only which row appears first.

## Prediction order can change the code

An autoregressive code can send $$X$$ first and then $$Y$$ given $$X$$, or reverse those roles. Shannon's chain rule assigns both decompositions the same ideal length:

$$
H(X)+H(Y\mid X)=H(Y)+H(X\mid Y)=H(X,Y).
$$

Suppose $$X$$ is uniform and $$Y=f(X)$$ for a one-way permutation $$f$$. Each variable determines the other, so both conditional Shannon entropies are zero. Computing $$Y$$ from $$X$$ takes polynomial time. We assume that no polynomial-time algorithm with polynomial-size advice can recover $$X$$ from $$Y$$ with non-negligible probability. [Theorem 13 of Finzi et al.](https://arxiv.org/html/2601.03220v2#S5.SS2) then gives a gap in the bounded quantities: the sum of time-bounded entropies for predicting $$Y$$ first exceeds the sum for predicting $$X$$ first by more than any fixed multiple of $$\log n$$, where $$n$$ is the bit length.

The authors test for an order effect using pairs of rows separated by eight Rule 30 updates. Input-first transformers reach the Shannon baseline. Output-first transformers leave a gap above it.

![Forward and reverse prediction losses for pairs of Rule 30 rows](/images/blog/epiplexity/owf-scaling.png)

*In the forward order, the transformer sees the earlier row before predicting the later one. In the reverse order, it sees the later row first. The plotted cost is the sum of the loss on the first row and the conditional loss on the second. Source: Finzi et al., [Fig. 4(a)](https://arxiv.org/html/2601.03220v2#S5.SS2).*

Here a row can have more than one predecessor. For instance, a single Rule 30 update sends both constant rows to the all-zero row. There is also a simple exact search for the predecessors. Rule 30 combines the left input bit by XOR with a function of the middle and right bits. Guess a pair of adjacent input bits and recover the bits to their left from the output, then check that the result closes around the ring. At most four guesses are needed per update, so working backwards for eight updates takes $$O(n\,4^8)$$ time for a ring of length $$n$$. The exact search is linear in ring length at this fixed horizon. The empirical comparison concerns the predictors reached by training.

### Chess: pretraining on moves first or on the final position first

The same change in order is possible with real game records. Finzi et al. train on two versions of the same Lichess games. Each record contains the move list and the final board position in FEN, a text notation for the board and game state. With moves first, the final position can be reconstructed by replaying the moves from the standard starting position. With the final position first, several move sequences may fit, and the predictor must assign probabilities to them. Both formats contain the same information and have the same joint Shannon entropy. At larger compute budgets the position-first version gives higher held-out loss and a larger requential model-code estimate.

![Estimated data and model costs for moves-first and position-first chess records](/images/blog/epiplexity/chess-entropy-and-epi.png)

*Left: estimated bits for encoding a chess record once the predictor is known. Right: estimated bits for describing the predictor. Both plots compare moves-first and position-first pretraining. Source: Finzi et al., [Fig. 4(c)](https://arxiv.org/html/2601.03220v2#S5.SS2).*

![Fine-tuning results on chess puzzles and Stockfish position evaluation](/images/blog/epiplexity/chess-metrics-bar.png)

*From left to right: estimated model-code length, chess puzzle accuracy and Stockfish position-class accuracy. Source: Finzi et al., [Fig. 7](https://arxiv.org/html/2601.03220v2#S6.SS1).*

The authors fine-tune the pretrained models on two tasks. One asks for the continuation of chess puzzles. The other presents a board position and asks the model to classify Stockfish's evaluation into one of nine buckets. On the second task, accuracy is about 28% after position-first pretraining and 21% after moves-first pretraining, as read from Fig. 7. Puzzle accuracy is similar. Predicting moves from the final board may teach the model something about what makes a position strong, but the experiment measures the resulting accuracy and leaves the mechanism open.

## Prediction with partially observed inputs

Changing the order changes what the predictor sees first. The [next experiments](https://arxiv.org/html/2601.03220v2#S5.SS3) change what it gets to see at all. The simulator uses a full input row, while the model has to predict the output from an incomplete row.

### Hiding input bits from a Rule 30 predictor

Start with a row $$Z$$ of 32 bits. Apply four Rule 30 updates to the complete row to obtain $$Y=f(Z)$$. Give the transformer only $$X=m(Z)$$, the starting row with its first $$h$$ bits removed, and train it to predict $$Y$$. For uniform $$Z$$, there are $$2^h$$ equally likely ways to fill the missing bits, so

$$
q(y\mid x)=2^{-h}\,\#\{z:m(z)=x,\ f(z)=y\}.
$$

To sample an output given the visible bits, choose one completion and run four updates. To score a particular output by enumeration, run the updates on every completion and count how many give that output. As $$h$$ increases from zero to five, the plotted transformers need more training compute to approach the corresponding prediction-loss baseline. The requential model-code estimate also grows.

![A Rule 30 simulation uses the full row while the transformer receives a masked row](/images/blog/epiplexity/hidden-bits-illustration.png)

*The simulator sees the complete input. The transformer sees the visible part and predicts the simulated output. Source: Finzi et al., [Fig. 5, setup](https://arxiv.org/html/2601.03220v2#S5.SS3.SSS1).*

![Rule 30 training losses and requential model-length estimates for zero to five hidden bits](/images/blog/epiplexity/induction-hard.png)

*Left: training loss for each number of hidden input bits, with dashed reference levels for uniform starting rows. Right: estimated bits for describing the corresponding predictors. Source: Finzi et al., [Fig. 5, measurements](https://arxiv.org/html/2601.03220v2#S5.SS3.SSS1).*

#### Conditional entropy of masked inputs

For uniform $$Z$$, observing the unmasked bits leaves exactly $$h$$ bits of uncertainty about the original row. In this experiment, distinct ways of filling the mask give distinct output rows. To see why, let $$z_j$$ be an input bit. The Rule 30 update at position $$i$$ is $$z_{i-1}\oplus(z_i\lor z_{i+1})$$, where $$\oplus$$ is XOR. Iterating four times shows that output bit $$j+4$$ is $$z_j$$ XOR a function of the next eight input bits. With the full output row, solve for the rightmost missing input bit first. For each missing bit to its left, the bits needed on the right are now known. This makes $$H(Y\mid X)=h$$ for uniform input. For uniform input, a dynamic program can also score an output prefix by counting consistent input rows through overlapping nine-bit windows. The loss curves show how much compute these transformers used. They leave open which algorithm the models learned.

The starting-row distribution matters for the reference level. The [released script](https://github.com/shikaiqiu/epiplexity/blob/3aa12a1be6a413fe9eaa41374a6a46a4a0d4e100/experiments/induction_hard.py#L84-L138) defaults to [1,000 Rule 30 updates before masking](https://github.com/shikaiqiu/epiplexity/blob/3aa12a1be6a413fe9eaa41374a6a46a4a0d4e100/soph/datasets/CA.py#L31-L42). Rule 30 merges the two constant rows on its first update, so the resulting distribution is supported on fewer than $$2^{32}$$ rows. The map from each completion to its output is still one-to-one given the visible bits, so $$H(Y\mid X)=H(Z\mid X)\le h$$ after those preliminary updates. Fig. 5 uses the uniform-input reference. We could not establish from the public script whether the plotted runs used those preliminary updates.

### Predicting with missing transition probabilities

The authors also test [random Markov chains](https://arxiv.org/html/2601.03220v2#S5.SS3.SSS1). To sample the next symbol, the simulator uses the row of its transition matrix for the current symbol. The transformer receives only some rows, so for a symbol whose row is missing it can use the transitions observed so far. The estimated model length is higher when some rows are supplied and others have to be inferred than when every row is supplied or every row is missing.

## Intermediate states in Rule 54

Hiding inputs changes the information available to make a prediction. Finzi et al. also change the targets used in training while keeping the final prediction of interest fixed. They ask two transformers to encode the row after 64 Rule 54 updates. One predicts that row directly. The second predicts a row every four updates, using earlier rows in the trajectory as context. The latter code sends 16 rows, including the final one, and charges for the extra tokens.

![Estimated total length and model length for direct and step-by-step Rule 54 prediction](/images/blog/epiplexity/eca-emergence.png)

*Direct prediction gives the shorter estimated total code at low compute budgets. At higher budgets, the code that encodes a row every four updates wins, even after charging for the intermediate rows. Source: Finzi et al., [Fig. 6](https://arxiv.org/html/2601.03220v2#S5.SS3.SSS2) and [Appendix C.8](https://arxiv.org/html/2601.03220v2#A3.SS8).*

The estimated model length falls once predicting the intermediate rows gives the shorter total code. To make that comparison, Finzi et al. need both the cost of describing each trained predictor and the cost of the rows it encodes. Held-out loss supplies the second cost. The first requires a way to describe the trained model.

## Model and data code lengths in the experiments

Each comparison starts with training runs and a target dataset to encode. Write $$D_{\mathrm{train}}$$ for the number of training tokens and $$D_{\mathrm{eval}}$$ for the number of tokens in the target dataset. Finzi et al. base their model-length estimates on a training recipe for reproducing the weights, which can be much shorter than recording the weights directly. For the data length they measure the resulting model's held-out cross-entropy, in bits per token, and multiply by $$D_{\mathrm{eval}}$$. The held-out sample used to estimate this rate can be smaller than the dataset whose code length we report.

### Prequential coding: the area above the final loss

In [prequential coding](https://doi.org/10.2307/2981683), applied to neural networks by [Blier and Ollivier](https://proceedings.neurips.cc/paper/2018/hash/3b712de48137572f3849aabd5666a4e3-Abstract.html), the encoder and decoder start from the same model and agree on the seed, optimiser and update rule. Before update $$i$$, both have the same model $$p_i$$. The encoder uses $$p_i$$ to send batch $$z_i$$ in about $$-\log_2 p_i(z_i)$$ bits. The decoder recovers the batch, and both sides use it to make the same update. After $$M$$ updates, decoding the prequential message has reproduced both the training batches and the final model $$p_M$$.

For an estimate of the model length alone, [Finzi et al.](https://arxiv.org/html/2601.03220v2#S4.SS1) subtract a second quantity: the cost of sending these same batches if the receiver were already given $$p_M$$. Leaving out the cost of describing the shared setup, the difference is

$$
\widehat L_{\mathrm{preq}}
=\sum_{i=0}^{M-1}
\left[-\log_2 p_i(z_i)+\log_2 p_M(z_i)\right].
$$

For a learning curve in bits per token, this is the area between the pre-update loss curve and the final-model loss, weighted by the number of tokens. A long period of improving predictions can produce a large area. If the final model has a small generalisation gap, its held-out loss can stand in for its loss on the training batches. The subtraction produces an estimate, with no decoding procedure for the model alone. Requential coding changes what the message contains so the decoder can reconstruct a student without ever seeing the original batches.

### Requential coding: reconstructing a student from batch choices

In [requential coding](https://arxiv.org/html/2601.03220v2#S4.SS2), a teacher learns from the original data and its successive checkpoints guide a student. The encoder and decoder use a shared seed to draw the same numbered list of candidate batches from the current student. The encoder uses [relative entropy coding](https://proceedings.mlr.press/v162/theis22a.html) to choose one candidate with the right probabilities: over the shared randomness, the chosen batch has the teacher's distribution. The encoder sends the chosen batch's position in the list. The decoder uses that number and the seed to regenerate the batch. Both copies of the student then train on the batch with the same update rule.

The sequence of batch numbers, together with the agreed setup, reconstructs the student. The teacher and the original batches stay with the encoder. The message length depends on how far apart the two models' predictions are. If $$q_i$$ is the teacher distribution and $$p_i$$ is the student distribution before update $$i$$, define

$$
d_i=\operatorname{KL}(q_i\Vert p_i)
=\mathbb E_{Z\sim q_i}\!\left[-\log_2 p_i(Z)+\log_2 q_i(Z)\right].
$$

Take a batch drawn from the teacher. On average, the student would need $$d_i$$ more bits than the teacher to encode that batch. The rate is finite only if the student can also generate every batch that the teacher can. [Qiu et al.](https://arxiv.org/html/2607.11883v1#A1.SS1) give a prefix code for the batch number. With that code, the expected message length at update $$i$$, conditional on the training history so far, is bounded by $$d_i+2\log_2(1+d_i)+\kappa$$ bits with $$\kappa<5.21$$. The logarithmic and constant terms are part of the bound for an actual message. When batches are large enough that these terms are small compared with the KL, the experiments estimate the model length by summing the KL terms. They can do this by sampling from the teacher directly, without searching through the student proposals and transmitting their numbers.

![Learning-curve schematics for prequential and requential model estimates](/images/blog/epiplexity/requential-illustration.png)

*Blue: the pre-update loss of the model trained on real data, minus its final loss. Red: the student–teacher loss gap on those real batches, an illustration of the requential cost when the teacher approximates the data distribution. The numerical requential estimate uses the KL between the teacher and student distributions. Source: Finzi et al., [Fig. 2(a) and Section 4.2](https://arxiv.org/html/2601.03220v2#S4.SS2).*

Prequential estimates were typically larger in [Finzi et al.'s comparisons](https://arxiv.org/html/2601.03220v2#S4.SS3). The rankings agreed best within groups of similar datasets. Prequential estimates can be computed from an ordinary training run. Requential estimates require training a second model and sampling its training batches from the teacher. The extra work buys an explicit coding scheme for the particular student.

### Model selection under the compute budget

A run only enters the comparison if reconstructing its predictor and then scoring the target dataset fit the compute budget. For a dense transformer with $$N$$ parameters, Finzi et al. count about $$2N$$ FLOPs for a forward pass and $$4N$$ for backpropagation per token. This gives the eligibility rule

$$
6N D_{\mathrm{train}}+2N D_{\mathrm{eval}}\le T.
$$

In a requential run, $$D_{\mathrm{train}}$$ counts the student tokens, since the decoder reconstructs the student. For conditional prediction, processing the context also costs FLOPs, although only predicted tokens contribute to the data code. The formula is an empirical proxy. The formal program must satisfy its own bound for sampling as well as for probability evaluation. Any weight reconstruction performed inside either operation counts against its runtime.

Among eligible runs and checkpoints, the authors minimise estimated model bits plus estimated data bits. They then take the model and data lengths from the same checkpoint, as in the 110-bit example. They vary model size and training duration, and smooth the shortest observed totals across budgets in [Appendix B.1](https://arxiv.org/html/2601.03220v2#A2.SS1). The resulting curves describe the runs they tried. Changing the architecture, optimiser or search over training configurations can change the estimates.

![Model selection by the combined length of the model and data codes](/images/blog/epiplexity/pareto-frontier.png)

*Each thin line traces two-part length over a training run. For each compute budget, choose a point by the sum of the two costs, then read off the model and data parts. Source: Finzi et al., [Fig. 2(b)](https://arxiv.org/html/2601.03220v2#S4).*

## Epiplexity and training-data selection

For a single corpus, the shortest combined code selects a predictor. For data selection, Finzi et al. repeat that calculation at a common compute budget and compare the selected model lengths as well as the data costs. In [Fig. 8(a)](https://arxiv.org/html/2601.03220v2#S6.SS2), they compare OpenWebText and Lichess records encoded character by character with pixel data. They use synthetic CIFAR-5M images for the image experiment, convert them to greyscale and encode each pixel as one token. At $$6\times10^{18}$$ FLOPs, the pixel data take the most bits to encode in total and the fewest to describe the model. Web text and position-first chess have model lengths of a similar order. The comparison describes those text and pixel representations.

![Estimated model and data lengths for OpenWebText, two chess formats and CIFAR-5M](/images/blog/epiplexity/natural-epi-stacked.png)

*Solid bars represent the model lengths and hatched regions represent the data lengths on a logarithmic axis. The paper's caption gives a target size of 1 billion tokens and Section 6.2 gives 5 billion, so we use the plot to compare the qualitative differences. Source: Finzi et al., [Fig. 8(a) and Section 6.2](https://arxiv.org/html/2601.03220v2#S6.SS2).*

For a larger-scale comparison in [Fig. 8(b)](https://arxiv.org/html/2601.03220v2#S6.SS3), the authors substitute published loss-scaling laws for learning curves. They estimate code lengths at $$10^{12}$$ tokens and $$10^{25}$$ FLOPs. The projection uses the fitted loss laws described in [Appendix C.9](https://arxiv.org/html/2601.03220v2#A3.SS9), while Fig. 8(a) uses actual transformer runs.

Comparing individual datasets is one use of the two costs. The authors also ask whether the model-length estimate changes when a training procedure changes the mixture of data sources. [Adaptive Data Optimization](https://proceedings.iclr.cc/paper_files/paper/2025/hash/923285deb805c3e14e1aeebc9854d644-Abstract-Conference.html) adjusts source weights during language-model training based on how losses are improving. When [Finzi et al. reanalyse the ADO runs](https://arxiv.org/html/2601.03220v2#S6.SS4), they find higher prequential estimates for the adaptive mixture, alongside better scores on the downstream benchmarks reported for those runs. Both measurements changed with the training mixture. The experiment leaves open whether the prequential estimate can predict which other mixtures will improve those benchmarks.

### Follow-up work

Later work uses code lengths both to study model compression and to change the data a learner sees during training.

- [Qiu et al., *Requential Coding*](https://arxiv.org/abs/2607.11883) use explicit student codes to obtain PAC-Bayes generalisation bounds for language models. Some larger students and ensembles need shorter codes to reach the same loss, at a higher decoding cost.
- [Su et al., *Epiplexity Guided Data Selection and Generation*](https://arxiv.org/abs/2608.11746v2) use loss improvements to change training data during a run. Their selection method adjusts the weight of sources based on estimated effects across domains. Their generation method rewards new batches that help a learner predict data from a buffer of generated examples. Both methods are evaluated on downstream tasks.

## Conclusion

Finzi et al. introduced epiplexity to compare how much structure a learner can extract from different datasets or different presentations of the same data at a fixed compute budget. They proposed two methods for estimating it in practice: prequential coding and requential coding.

## References

1. M. Finzi, S. Qiu, Y. Jiang, P. Izmailov, J. Zico Kolter and A. G. Wilson. [From Entropy to Epiplexity: Rethinking Information for Computationally Bounded Intelligence](https://arxiv.org/abs/2601.03220v2). arXiv preprint, 2026.
2. P. D. Grünwald. [The Minimum Description Length Principle](https://mitpress.mit.edu/9780262072816/the-minimum-description-length-principle/). MIT Press, 2007.
3. M. Li and P. Vitányi. [An Introduction to Kolmogorov Complexity and Its Applications](https://doi.org/10.1007/978-0-387-49820-1). 3rd ed., Springer, 2008.
4. A. P. Dawid. [Statistical Theory: The Prequential Approach](https://doi.org/10.2307/2981683). *Journal of the Royal Statistical Society: Series A*, 1984.
5. L. Blier and Y. Ollivier. [The Description Length of Deep Learning Models](https://proceedings.neurips.cc/paper/2018/hash/3b712de48137572f3849aabd5666a4e3-Abstract.html). NeurIPS 2018.
6. L. Theis and N. Y. Ahmed. [Algorithms for the Communication of Samples](https://proceedings.mlr.press/v162/theis22a.html). ICML 2022.
7. S. Qiu, M. Finzi, Y. Zheng, K. Zhang and A. G. Wilson. [Requential Coding: Measuring Model Compressibility by Coding Data Instead of Parameters](https://www.andrew.cmu.edu/user/kunz1/Publications.html). NeurIPS 2026. [arXiv version](https://arxiv.org/abs/2607.11883).
8. Y. Jiang, A. Zhou, Z. Feng, S. Malladi and J. Z. Kolter. [Adaptive Data Optimization: Dynamic Sample Selection with Scaling Laws](https://proceedings.iclr.cc/paper_files/paper/2025/hash/923285deb805c3e14e1aeebc9854d644-Abstract-Conference.html). ICLR 2025.
9. E. Su, A. Potapczynski, S. Qiu, E. Hughes and A. G. Wilson. [Epiplexity Guided Data Selection and Generation for Out-of-Distribution Generalization](https://arxiv.org/abs/2608.11746v2). NeurIPS 2026.
