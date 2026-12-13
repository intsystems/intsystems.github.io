<img width="134" height="511" alt="image" src="https://github.com/user-attachments/assets/07d1493b-f456-4459-9938-9edb9ceaf4b1" />---
edit: true
title: How complex is your neural network?
lang: en
date: '2026-12-13'
read_time: 6
authors:
- Pavel Alyabushev
- Sergey Dementiev
- Vladimir Kurdyukov
- Georgii Chirkov
summary: A hands-on look at AIC, BIC and minimum description length with the DL Complexity
  library, comparing model complexity, memorization and quantization.
tags:
- bmm
- model complexity
- MDL
- Deep Learning
cover: /images/blog/dl-complexity/parameter-count.png
---

*What a parameter count leaves out*

AIC and BIC charge a model for every parameter it uses. Now take two versions of the same network, one with full-precision weights and one with rounded weights. The parameter count stays the same even if one file is much smaller. What would you want to know before sending either model to someone?

## The parameter-count trap

Think of two books. One has a thousand pages, but every page repeats the same sentence. The other is a single page of random characters. You could dictate the thick book over the phone in a few seconds. Try doing that with the thin one.

![A thousand identical pages versus one page of random characters.](/images/blog/dl-complexity/parameter-count.png)

## Complexity as description length

Suppose you have the inputs and I have the labels. I can send you my model, then use its predictions to tell you which label each input got. A label the model gives probability one half costs one bit in an ideal code. A label it gives probability one eighth costs three. A confident mistake makes the message longer.

How many bits did we spend altogether? The minimum description length (MDL) principle favours the shortest complete explanation. In a two-part code we pay once for the model and again for the labels given the model you receive.

## Many roads, different meanings

BIC uses the fit and the parameter count. A prequential code counts how many bits we spend predicting each new block of labels from the ones we have already seen. A compression bound can upper-bound the error of a decoded classifier under specific assumptions. We started with what we could calculate from fitted checkpoints: AIC, BIC and two-part code length.

## What happens if we make a model memorize?

We trained four classifiers on the same small task. Each example is a sequence of six positions, each with four independent standard normal features. Two of those features determine the probability of the label through a logistic rule. A linear model that sees all 24 features can express this rule. To give the more flexible models something to memorize, we reversed 48 of the 192 training labels at random. The 2,048 held-out labels came from the original rule with no extra flips.

We compared a linear classifier, a small MLP with one hidden layer, a wide MLP with two hidden layers, and a one-layer transformer with two attention heads. Each model got 200 full-batch Adam updates per run. We repeated the comparison on five independently generated train/test splits. Within each split, every architecture saw the same examples and label flips.

![Training and test log-loss across five splits.](/images/blog/dl-complexity/train-test-loss.png)

*Dots show mean log-loss per label across five splits. The whiskers span the smallest and largest observed values. Lower is better. Training and test labels differ in that only the training set has the extra flips.*

The wide MLP and the transformer drove training log-loss close to zero, even with a quarter of the labels flipped. On the test set the wide MLP got about 64% of the labels right and the transformer got about 60% right. Yet the wide MLP had the worse log-loss. A model can get more labels right and still lose on log-loss by assigning very low probabilities to some correct labels.

| Model | Parameters | Train loss | Test loss | Accuracy | AIC | BIC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear | 50 | 0.559 | 0.563 | 70.5% | 315 | 478 |
| Small MLP | 434 | 0.004 | 1.167 | 66.0% | 870 | 2,283 |
| Tiny transformer | 2,594 | &lt; 0.001 | 2.619 | 59.9% | 5,188 | 13,638 |
| Wide MLP | 19,970 | &lt; 0.001 | 4.333 | 63.6% | 39,940 | 104,992 |

*Mean over five splits. Losses are in nats per label. AIC and BIC are criterion scores.*

## Which scores agree?

AIC and BIC ranked all four models in the same order as test log-loss on every split. Take AIC. The small MLP gained about 213 points from its better fit but paid 768 more for its parameters. BIC charged even more for those parameters. Keep the setup in mind when reading that agreement: the signal is linear, we trained on 192 examples, and only the training set had the extra label flips.

## What changes when you count the actual message?

We encoded the linear model and the two MLPs at eight bits per weight index. The library counted the bytes, including the header, and used the decoded model’s probabilities to price the labels.

| Model | Model bits | Label bits | Total bits |
| --- | ---: | ---: | ---: |
| Linear | 5,739 | 154.89 | 5,894 |
| Small MLP | 12,861 | 1.13 | 12,862 |
| Wide MLP | 173,638 | &lt; 0.001 | 173,638 |

*Mean over the same five runs. Label lengths are ideal lengths from the decoded probabilities.*

The wide MLP saved about 155 label bits over the linear model and spent about 168,000 more on the weights and header. AIC, BIC and total code length agree on the order of these three models. Count the labels alone and the order reverses. The stock codec rejected the transformer, so we have only AIC and BIC for that model.

## Try it on a model you have trained

From a checkout of the [DL Complexity repository](https://github.com/intsystems/dl-complexity), install with `python -m pip install -e .`. Pass a fitted PyTorch classifier and its labeled data to the library, for example the linear model above. The same likelihood pass supplies both AIC and BIC.

```python
from dl_complexity import ComplexitySuite, DataSource, ModelContext
from dl_complexity.criteria import AIC, BIC, WAIC
from dl_complexity.compression import BinaryModelCodec
from dl_complexity.coding import TwoPartMDL, prepare_two_part
from dl_complexity.integrations.torch import (
    CategoricalLikelihood, prepare_fit_statistics,
)

context = ModelContext(model.eval(), likelihood=CategoricalLikelihood())
data = DataSource.from_tensors(x_train, y_train)
fit = prepare_fit_statistics(context, data=data)
coded = prepare_two_part(
    context, data=data, codec=BinaryModelCodec("quantized", bits=8)
)
suite = ComplexitySuite(
    {"aic": AIC(), "bic": BIC(), "mdl": TwoPartMDL(unit="bits"),
     "waic": WAIC()}, errors="collect"
)
report = suite.estimate(context=context, data=data,
                        inputs={"aic": fit, "bic": fit, "mdl": coded})
for name, outcome in report.items():
    if outcome.result is None:
        print(name, outcome.requirements.status.name)
    else:
        q = outcome.result.primary
        print(name, f"{q.value.item():.2f}", q.unit)
```

For seed 7, the linear model gives aic 315.81 native_ic, bic 478.68 native_ic, mdl 5907.67 bits, and waic MISSING_INPUTS.

## Which scores are easy to run?

**AIC and BIC.** Once you have the fitted model, you need one likelihood pass and the parameter and observation counts. Comparing two checkpoints is straightforward when they use the same labeled data and likelihood.

**Two-part MDL.** You need a compatible codec. The library encodes the model, decodes it, and scores the decoded predictions. The result gives you a model bill and a label bill. Those details matter more than the total alone if you want to understand why a model is expensive.

**WAIC and prequential MDL.** WAIC needs pointwise likelihoods from multiple posterior draws. A single fitted set of weights gives us no such draws, which is why the example reports missing inputs. A prequential code needs predictions made before each block of labels is revealed. Preparing those predictions may mean fitting or updating a model repeatedly. The [repository notebook](https://github.com/intsystems/dl-complexity/blob/master/examples/demo.ipynb) runs blockwise, online and replay coding on one synthetic sequence. With fixed temperature, replay used about 120 bits and blockwise coding used about 130. The training budgets differ in that demo.

## The same network can have several price tags

We also used a fixed network to generate 20,000 labels across four classes. We gave its weights between one and sixteen bits per index, decoded each version and asked it to predict the same labels. Here are three points from that sweep.

![Model and label bits for four-, six- and eight-bit quantization.](/images/blog/dl-complexity/quantization.png)

Six bits gave the shortest message. Moving from four to six made the network more expensive to send, but its predictions improved enough to save nearly 8,800 bits on the labels. Moving from six to eight saved only another 470 bits on labels and added 3,008 bits to the model. The architecture and parameter count stayed the same throughout.

## Back to the flipped labels

Would I send the wide MLP in the first experiment? It encoded the training labels for almost nothing, but the receiver would have to download a much larger file and would get worse predictions on new sequences. If all I could see were the label bits, I would have picked the wrong model for that job.
