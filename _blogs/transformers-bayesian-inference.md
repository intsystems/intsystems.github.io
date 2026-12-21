---
edit: true
title: "How a Transformer Learns Bayesian Inference"
lang: en
date: 2026-12-21
read_time: 7
authors:
  - Danila Chernousov
summary: "A coin comes up heads three times. Can a transformer learn the probability of another heads if all we ever show it are coin tosses?"
tags:
  - bmm
  - Bayesian inference
  - Transformers
cover: /images/blog/transformers-bayesian-inference/coin.png
---

A coin comes up heads three times in a row. If we know the coin is fair, the chance of heads on the next toss is still one half. Now suppose we picked it from a box where each coin has its own bias. Three heads give us reason to think we drew a coin that lands heads more often. Our prediction for the next toss changes. This is a simple example of Bayesian inference.

Samuel Müller and his coauthors trained a transformer to make predictions like this. They generated many small datasets, hid some of the answers in each one, and trained the network to predict them from the examples it could see.

## What do three heads tell us?

Imagine drawing a coin by picking its probability of heads, $$p$$, uniformly between zero and one. Before the first toss, the average chance of heads is one half. We keep the same coin for the whole sequence and toss it independently each time.

How likely are three heads in a row? For a coin with $$p=0.9$$, the chance is $$0.9^3=0.729$$. For a coin with $$p=0.1$$, it is just $$0.001$$. The observed sequence is 729 times as likely with the first coin.

We can make the same calculation for every possible value of $$p$$. Each value gets a weight proportional to $$p^3$$, the probability of seeing our three heads. To predict the fourth toss, we average $$p$$ with those new weights:

$$
P(\text{heads on toss four}\mid\text{three heads})
=\frac{\int_0^1 p\cdot p^3\,dp}{\int_0^1 p^3\,dp}
=\frac{1/5}{1/4}=0.8.
$$

That 80% is the *posterior predictive probability*. It depends both on what we observed and on how we picked the coin. In the figure, the dashed line is flat because all intervals of equal width were equally likely before we tossed the coin. After three heads, much more of the area under the curve sits near the right edge, where heads are common.

![The prior density is flat across coin biases. After three heads the posterior density rises toward coins with a high probability of heads.](/images/blog/transformers-bayesian-inference/coin.png)

## How can a network learn that 80%?

Suppose we can draw coins and toss them but have no way to calculate the integral. We draw a coin, toss it four times, show the network the first three outcomes, and ask it to predict the fourth. Then we draw a fresh coin and repeat. If we kept the same coin throughout training, the network could simply learn how often that coin lands heads. Drawing a fresh one gives the network practice inferring a new coin's bias from a few tosses.

The network never sees 0.8 as a target. Every fourth toss gives it just one outcome. So where does the number come from?

Look only at sequences that start with three heads. In the long run, 80% of them continue with heads and 20% with tails. Suppose the network predicts heads with probability $$q$$. A head costs it $$-\log q$$ and a tail costs it $$-\log(1-q)$$. For these sequences, the average penalty, called binary cross-entropy, is

$$
-0.8\log q-0.2\log(1-q).
$$

This expression is smallest at $$q=0.8$$. Guessing 0.99 incurs a heavy penalty whenever tails comes up. Guessing 0.5 gives too little probability to heads. The outcomes themselves supply all the feedback the network needs to learn the Bayesian prediction in this example.

In the paper, drawing a coin becomes drawing a rule that relates an input $$x$$ to an answer $$y$$. For example, $$x$$ might be the floor area of an apartment and $$y$$ its rent. The generator draws a rule, produces a dataset of input and answer pairs, then draws a fresh rule for the next dataset. The distribution it draws those rules from is the *prior*. The authors call a network trained on datasets from such a generator a *Prior-Data Fitted Network* (PFN).

## What happens when a new dataset arrives?

The network receives several examples with their answers, along with the input for a new example. Change one of the known answers and the prediction can change immediately, even though the network's weights stay fixed. Shuffling the examples should leave the prediction unchanged, so the transformer receives no position numbers for them.

For classification, the network returns a probability for each class. For a numerical answer, a single average can hide something important. Suppose outcomes near −3 and +3 are equally plausible. Their average is near zero, even if an outcome near zero is unlikely. The authors divide the range of answers into a fixed number of intervals. They choose the boundaries so that each interval contains roughly the same share of answers across the generated training data. For a new input, the network assigns a probability to each interval. If the intervals are fine enough, both peaks can show up in the prediction.

## How close does the network get to the Bayesian answer?

With the coins we could check the prediction by hand. The authors wanted a similar check for a harder problem. Imagine seeing a few noisy observations of a curve and having to predict its height at another point. How much uncertainty should the prediction allow?

They drew curves from a *Gaussian process*. In this model, the function values at any finite collection of inputs have a joint normal distribution. The dependence between those values determines how much seeing the curve at one point tells us about its height elsewhere. When the model parameters and observation noise are known, we can calculate the predictive distribution exactly and check both the centre and the spread of the network's prediction.

![Gaussian process prediction from four noisy observations. The estimated curve has a narrow band near the observations and a wider band in the gap between them.](/images/blog/transformers-bayesian-inference/gp.png)

In this illustration, the dots are observations. At each input, the shaded band contains 95% of the possible function values under the model, given those observations. The band narrows near the dots. Several quite different curves could pass through the gap in the middle.

The authors trained the network on one set of curves and tested it on fresh curves drawn by the same rules. As training progressed, its predictions approached the exact distribution. They then let the scale on which a curve varies change from one dataset to the next. A few observations might fit both a smooth curve and a short stretch of a more winding one. The prediction now has to allow for both explanations, just as we allowed for several possible coin biases.

On this task the trained network could produce predictions faster than methods that fitted the parameters anew for each dataset. The network had already spent time learning from synthetic curves. That investment can serve many subsequent datasets if the same generator suits them.

## What happened on real tables?

So far the researchers chose the rules that generated the data. Next they took real tables, kept two classes in each task, and showed the network a few rows with known labels. For each remaining row, it estimated the probability of the first class. The researchers then checked how often it ranked a member of that class above a member of the other.

The PFN that ranked examples best on average had trained on synthetic tables whose labels came from a randomly drawn neural network. The comparison included logistic regression and tree-based methods. On these tables the PFN's estimated probabilities also agreed well with the observed class frequencies.

The test used tables with no missing values and only a few known labels per task. With so little evidence, the choice of training tasks matters. Imagine a generator that always produces smooth curves. Faced with a sudden jump and few observations on either side, the network might confidently draw a smooth line through it.

## What does the network learn?

The coin example shows why predicting hidden answers can teach a network a Bayesian probability, even when nobody supplies that probability as a training target. The experiment with curves lets us check how closely an actual network approximates the calculation. When we use it on a new problem, the prediction draws on two sources: the examples we give it now and the rules that generated its training tasks. With only a handful of examples, those rules can have a large say in the answer.

## Paper

Samuel Müller, Noah Hollmann, Samuel Pineda, Josif Grabocka, and Frank Hutter. *Transformers Can Do Bayesian Inference*. ICLR, 2022.
