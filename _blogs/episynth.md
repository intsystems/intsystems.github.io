---
edit: true
title: "episynth: A Python Library for Epiplexity Estimation and Synthetic Time Series Generation"
lang: en
date: 2026-12-21
read_time: 12
authors:
  - Danila Chernousov
  - Mark Ikonnikov
  - Daniil Kazachkov
  - Alexey Kravatskiy
summary: "Meet episynth, our Python library for comparing synthetic forecasting data: generate reproducible tasks, train a probabilistic model, measure learning progress, and evaluate transfer to real time series."
tags:
  - Information Theory
  - Epiplexity
  - Data Selection
  - Time Series
  - BMM
cover: /images/blog/episynth/transfer_results.png
---

## Which synthetic data should you train on?

Imagine you’ve trained two forecasting models on synthetic data.
One learned to predict a chaotic system, the other learned to follow a mix of smooth curves and repeating patterns.
By our measure, the first model made more progress during training.
Which one would you trust to forecast next week’s sales?

We tried a version of that experiment with 11 ways to generate time series.
**The learning curve pointed us to Chaotic.
A simple forecast that repeated the last season beat it.**

We tried three fresh starting points for the model and two training budgets.
The same generator lost to the baseline every time.

We built **[episynth]** to find out what a learning curve can tell us about the data behind it.
You can generate a series, train a forecaster, measure how much it learned, and check how well its forecasts hold up on real data.
Let’s try a small example on a CPU, then see what happened when we took the models out of their synthetic worlds.

[Source code](https://github.com/intsystems/Epiplexity/tree/main/src/episynth) · [Documentation](https://intsystems.github.io/Epiplexity/) · [Demo notebook](https://github.com/intsystems/Epiplexity/blob/main/experiments/demos/demo_estimators.ipynb)

## How do we give each generator a fair shot?

Say you’ve written a generator that makes convincing sales figures.
You’d like to know whether training on them will help a model forecast real sales.
You could also mix them with data from other generators and see whether the blend works better.

In `episynth`, you can swap out the generator while keeping the model, the forecasting task, and the number of training examples fixed.
We use [Moirai](https://arxiv.org/abs/2402.02592v2), a model that predicts a range of possible outcomes and how likely they are.
You can also use the generators on their own.

## Start with reproducible synthetic series

The package requires Python 3.10 or newer. Install it from the repository in an activated environment:

```bash
git clone https://github.com/intsystems/Epiplexity.git
cd Epiplexity
python -m pip install -e .
```

Generating data takes a few lines:

```python
from episynth.generators import Waveform

generator = Waveform(length=64)
series = generator.generate([0, 1])
print(series.shape)  # (2, 64)
```

Each seed identifies a series, so you can revisit examples and construct separate training and held-out seed ranges. Window selection also depends on the series seed, independently of batch composition. This makes it possible to compare runs using the same examples without storing every generated window.

We use the same 11 families of generators as [*Mix, Don't Pick*](https://arxiv.org/abs/2606.09912v1): KernelSynth, ETS, Waveform, SDE, StepFunction, TSI, ARIMA, fBm, GARCH, Chaotic, and TimeSynth.
Together they cover smooth variation, trends, seasonality, discontinuities, stochastic dynamics, and changing volatility.

![Example series from the eleven synthetic generator families](/images/blog/episynth/generator_gallery.png)

*Figure 1. Examples of the available priors, independently standardized for display. These illustrate generator behavior; they are not archived training traces.*

For expensive generators, `episynth.corpus` writes seeded series to disk for reuse. The training interface accepts either these corpora or online generation, and `Mixture` combines sources into an equal mixture. This lets you change the data source while keeping the rest of the experiment fixed.

## What the learning-curve measurement means

Imagine sending a friend a long time series.
You could send a short program that predicts each reading, then tell them how to correct its mistakes.
How much of your message goes into the program itself?

That’s the idea behind [epiplexity](https://arxiv.org/html/2601.03220v2#S3).
Of all the ways to send the series that fit your computing budget, look for the shortest total message.
Epiplexity measures the part that describes the model.

We can’t try every possible program.
Instead, we watch one model learn.
We give it a stretch of history, ask it to predict what comes next, and score its prediction **before** showing it the answer.
Then we let it learn from that example.
This is called **prequential prediction**.

A confident wrong guess costs more bits than a good prediction.
Now imagine the model had been as good on day one as it was at the end.
How many bits would we have saved?

Suppose the first two batches cost 10 and 6 bits, with two forecasts in each batch.
The trained model averages 3 bits per forecast on fresh data.
At that rate, four forecasts would cost 12 bits.
We spent 16, so the extra cost was **4 bits**.

Plot the cost as the model learns and draw a horizontal line at its final average on fresh data.
That extra cost is the **area** between the curve and the line, counting anything below the line as negative.
We use it to estimate epiplexity.
For continuous readings, these bits come from the model’s probability density, and depend on the units you use.

A slow learner can rack up a large area even on a series you could describe in three words.
Take `1, 1, 1, …`.
The rule is “always print one.”
Imagine a model that keeps betting a little on zero.
Its bets get smaller, but if they shrink slowly enough, the extra cost keeps growing.
In [our paper] we give an example where two ways of estimating epiplexity both grow without bound, even though the same tiny program describes the whole series.

That’s one reason we treat the area as a clue about learning.
There’s another wrinkle once we take the model somewhere new.

## What did the model learn?

Imagine two sensors whose readings hover around zero.
On one, a high reading tends to be followed by another high reading.
On the other, a high reading tends to be followed by a low one.
Give them the same amount of random noise.

| Latest reading | Sensor A’s expected next reading | Sensor B’s expected next reading |
| :-- | --: | --: |
| +10 | +8 | −8 |
| −10 | −8 | +8 |

Knowing the latest reading helps equally on both sensors.
If the learning algorithm treats the two signs symmetrically, the models can even trace out identical loss curves.
But plug the model trained on B into sensor A.
After a reading of +10, it predicts −8 when the expected reading is +8.
That’s a gap of 16 units.

Under the assumptions in [our paper], the two other scores we’ll try below can also agree for these sensors.
The learning curve tells us how much better the model got at its own task.
**Which way should it bet on the next reading?**
For that, we need to know something about the sensor we care about.

## Try it on your CPU

Let’s measure the area for a small model trained on Waveform.
From the repository root, run this command with a fresh output directory.

```bash
python -m episynth.train \
  --config publications/technical_report/examples/prequential.json \
  --out build/waveform-cpu
```

The command trains a one-layer Moirai model on 256 windows in batches of eight.
Each window gives it 16 or 32 past readings and asks it to forecast the next 16.
At the end, we score a smoothed version of the model weights, the exponential moving average (EMA), on 128 fresh windows.

You can now get the area back from the saved losses without training again.

```python
from episynth.estimators.prequential import PrequentialEstimator

scores = PrequentialEstimator(variant="ema").from_run_dir("build/waveform-cpu")
print(scores["model_part_bits"] / scores["n_windows"])
```

The [recorded CPU run] gave **5.80 bits per training window**.
When we ran the example again for this post, we got 5.85.
Try changing `"ema"` to `"raw"` to see how much the result depends on which weights you use at the finish line.
The area can even be negative if the final model does poorly on fresh windows.

Have a series of your own?
Our [sunspot example] reads annual counts from two separate periods, one for training and one for testing.
You can use the same approach to measure learning on recorded observations.

The [demo notebook] walks through two more questions on a CPU.
How much would it cost to teach a second model to copy the first model’s predictions?
And how much does seeing the past help a model predict the future?
We’ll come back to both when we compare generators.

## Do the forecasts hold up on real data?

For [our paper], we scaled up from the CPU example to all 11 generators.
We trained the same 10.75-million-parameter Moirai transformer from scratch at approximately **2 million and 40 million windows per generator**, with a horizon of 64.
We evaluated the final EMA models without fine-tuning on 55 short-term [GIFT-Eval](https://arxiv.org/abs/2410.10393v2) configurations.

Say a model predicts a 90% chance of selling fewer than 100 units tomorrow.
How do we score that forecast when we see the actual sales?
We use **CRPS**, a score that compares the probabilities the model gave to all possible thresholds with what happened.

For each task, we divide the model’s score by the score of a simple forecast that repeats the previous season.
For a weekly pattern, that means using last Monday’s sales to predict this Monday’s.
We combine the ratios across tasks with a geometric mean, giving every task equal weight.
**Lower is better. A ratio below one beats the seasonal baseline.**

| Generator | Area (million nats), 2M | CRPS ratio, 2M | Area (million nats), 40M | CRPS ratio, 40M |
| :-- | --: | --: | --: | --: |
| KernelSynth | 68.4 | **0.678** | 926.1 | **0.639** |
| ETS | 26.7 | 0.731 | 138.6 | 0.717 |
| Waveform | 70.9 | 0.818 | 1061.2 | 1.373 |
| Chaotic | 126.2 | 1.171 | 1956.6 | 1.285 |

*Four generators from the original experiment. Areas use the EMA endpoint and are reported in million nats, before conversion to bits. The correlations below use all eleven priors.*

KernelSynth came first and ETS second at both budgets.
Chaotic had the largest area but lost to the seasonal baseline.
How closely did the two rankings line up across all 11 generators?
The rank correlations between area and CRPS ratio were −0.18 at 2M and 0.00 at 40M.
With only 11 generators, those estimates leave plenty of room for uncertainty.

![Excess prequential area versus downstream CRPS ratio for all eleven priors at both budgets](/images/blog/episynth/transfer_results.png)

*Figure 2. Each filled point represents one prior. The open Waveform point is an additional initialization, excluded from the correlations. The dashed line marks seasonal-naive performance.*

### Did we get unlucky with the starting weights?

We had a good reason to ask.
When we trained on Waveform a second time at 40M, the area barely moved, from 1,061.2 to 1,063.6 million nats.
Yet the CRPS ratio went from 1.373 to 0.972, enough to flip which side of the baseline we landed on.

So we ran the full comparison again with three fresh initializations.
That’s 11 generators × two budgets × three starting points, or 66 training runs.

The rankings by area barely changed across starting points.
At 40M, all three rankings were identical.
**When we picked the generator with the largest area, we got Chaotic six times out of six.**
It lost to the seasonal baseline every time, while KernelSynth gave the best overall forecasts in all six comparisons.

### Do other measurements rank the generators better?

Remember the idea of teaching a second model?
In **requential coding**, a teacher guides a student by choosing examples for it to learn from.
We estimate how much information that takes by adding up the differences between their predictive distributions, measured in bits (KL divergence).

At 2M training windows, this score and the area put the generators in almost the same order (Spearman ρ = 0.95).
Both picked Chaotic.
In the original runs we only tested this method with a 2M-window teacher budget.
We tried both budgets in the replication, and the link to forecast accuracy stayed weak.

![Arrows connect prequential area and estimated requential KL for eleven generators at 2M windows](/images/blog/episynth/prequential_to_requential_crps_2m.png)

*Figure 3. Each arrow connects the prequential area to the estimated requential KL for one generator. Its height is the archived CRPS ratio of the original pretrained forecaster. The KL estimate excludes coding overhead.*

Predictive V-information measures how many bits of forecast log-loss are saved by using the context. We train a pair of forecasters with and without context and score them on the same held-out windows. At 40M windows, ETS and Chaotic both saved about 403 bits per window, with very different downstream CRPS ratios of 0.717 and 1.285. Across all eleven generators, the rank correlations with CRPS were −0.19 at 2M and −0.24 at 40M.

![Predictive V-information versus archived CRPS for each generator at 2M and 40M windows](/images/blog/episynth/v_information_vs_crps.png)

*Figure 4. The horizontal axis shows the held-out gain from context. The vertical axis shows the CRPS ratio of the original pretrained forecaster. The open marker is the additional Waveform initialization.*

We repeated the two coding measurements and the overall forecasting scores across three initializations.
The context experiment and the task-by-task comparisons below use the original runs.

## What if we look at the real series first?

Suppose you have a year of sales figures and need to forecast next week.
You already know quite a bit about your target.
How often do peaks repeat?
How long does a jump in sales tend to last?

We used a toolkit called **catch22** to summarize each stretch of history with 22 numbers.
We did the same for synthetic stretches of the same length.
Then we asked which generator produced close matches to the real history available at forecast time.

One method looks at the distance to the fifth-nearest synthetic example (5-NN).
Another compares the two collections of summaries as a whole (Gaussian MMD).
Within a forecasting task, closer matches tended to give better forecasts.
At 40M, the average rank correlations between similarity and accuracy were 0.47 and 0.41, respectively.

But would you pick the winner that way?

## How should you choose a generator?

We tried one more approach.
Imagine setting aside all the sales datasets, testing the models on the other kinds of real data, and taking the winner back to sales.
We repeated that exercise with each dataset family in turn.

Here’s how the selection rules did in the original experiment.
Each number is the relative CRPS of the forecasts we ended up with.
Lower is better.

| How we picked a generator | 2M windows | 40M windows |
| :-- | --: | --: |
| Largest prequential area | 1.171 | 1.285 |
| Highest requential KL | 1.171 | — |
| Biggest gain from context | 0.731 | 0.717 |
| Closest synthetic neighbors (5-NN) | 0.780 | 0.703 |
| Closest distribution of summaries (MMD) | 0.858 | 0.769 |
| Best forecasts on other real dataset families | **0.678** | **0.639** |

At 40M, the last rule picked KernelSynth every time, whichever family we held out.
That’s a useful starting point if you’re choosing a generator for a new project.
We tested one model architecture on short-term forecasts, and this comparison was exploratory.
We also had to train the candidates to compare them, so we haven’t shown that this saves compute.

If you have a new generator, try it alongside KernelSynth and ETS.
Give each model the same training budget.
Set aside real series, forecast as far ahead as your application needs, and repeat with a few different starting weights.
Use the learning curves to see what happened during training.
Let the forecasts on those held-out series decide where you spend your next training budget.

The [demo notebook] and [technical report] walk through the code.
[Our paper] explains the theory, and the [reproduction scripts] rebuild the comparisons from the saved runs.
Danila Chernousov (`Chernousovdv`) ran the original training experiments.

[episynth]: https://github.com/intsystems/Epiplexity
[our paper]: https://github.com/intsystems/Epiplexity/blob/main/publications/cpal2027/main.pdf
[recorded CPU run]: https://github.com/intsystems/Epiplexity/blob/main/publications/technical_report/main.pdf
[sunspot example]: https://github.com/intsystems/Epiplexity/blob/main/publications/technical_report/examples/observed_rows.py
[demo notebook]: https://github.com/intsystems/Epiplexity/blob/main/experiments/demos/demo_estimators.ipynb
[technical report]: https://github.com/intsystems/Epiplexity/tree/main/publications/technical_report
[reproduction scripts]: https://github.com/intsystems/Epiplexity/tree/main/publications/cpal2027#reproduce-the-figures-and-tables
