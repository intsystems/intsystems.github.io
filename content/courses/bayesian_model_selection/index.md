---
title:
  en: Bayesian Model Selection
  ru: Байесовский выбор моделей
type: bachelor
site: https://github.com/intsystems/Bayesian-Model-Selection
---

### About

The course is a mathematically rigorous introduction to Bayesian statistics and related fields: building Bayesian models of data and inference in them, prior distributions and evidence, the EM algorithm, Markov chain Monte Carlo, and Bayesian optimization.
It covers optimal Bayesian forecasts and how to construct them, handling non-linearities, inhomogeneities, and missing values in data, and the evolution of the optimal model over time.

The course runs for two semesters: part I in the fall, part II in the spring.
This year's slides, assignments, and deadlines are in the [course repository](https://github.com/intsystems/Bayesian-Model-Selection).
Class times are in the [schedule](/education).

### Topics

#### Fall (part I)

1. Introduction. A refresher on probability theory and statistics.
2. Naive Bayes classifier. Exponential family of distributions.
3. Bayesian linear regression and evidence.
4. Evidence and feature selection in linear and logistic regression.
5. Bayesian logistic regression.
6. EM algorithm and variational EM algorithm.
7. Gaussian processes for modeling model evolution.
8. Building adequate multimodels.
9. Markov chain Monte Carlo (MCMC) methods.

#### Spring (part II)

<span class="todo">TODO: spring semester topics (the page will appear by spring).</span>

### Assignments

Fall: 4 theoretical assignments (individual) and 1 applied assignment.
<span class="todo">TODO: spring semester assignments (competition, tests?).</span>

The exam is written and oral; the oral part can be replaced by a talk on a topic of your choice.

### Grading

<span class="todo">TODO: confirm the scheme for 2026/27.</span>

Each theoretical assignment gives up to 50 or 100 points; the applied assignment and the competition give up to 150.
The author of the best solution gets double points (bonus points).
The oral and written exams add up to 250 points.
The final grade is scaled to the maximum possible score, excluding bonus points.

### Prerequisites

Probability theory, basics of machine learning, linear algebra, and optimization methods.

### Literature

1. Barber D. Bayesian Reasoning and Machine Learning. Cambridge University Press, 2012.
2. Chewi S. [Log-Concave Sampling](https://chewisinho.github.io/main.pdf). 2026.

### Previous Years

Materials of previous years are on machinelearning.ru (in Russian).

| Academic year | Fall (part I) | Spring (part II) |
| :-- | :-- | :-- |
| 2025/26 | [Fall 2025](http://www.machinelearning.ru/wiki/index.php?title=%D0%91%D0%B0%D0%B9%D0%B5%D1%81%D0%BE%D0%B2%D1%81%D0%BA%D0%B8%D0%B9_%D0%B2%D1%8B%D0%B1%D0%BE%D1%80_%D0%BC%D0%BE%D0%B4%D0%B5%D0%BB%D0%B5%D0%B9_%28%D1%82%D0%B5%D0%BE%D1%80%D0%B8%D1%8F_%D0%B8_%D0%BF%D1%80%D0%B0%D0%BA%D1%82%D0%B8%D0%BA%D0%B0,_%D0%90.%D0%90._%D0%90%D0%B4%D1%83%D0%B5%D0%BD%D0%BA%D0%BE,_%D0%9A.%D0%94._%D0%AF%D0%BA%D0%BE%D0%B2%D0%BB%D0%B5%D0%B2,_%D0%92.%D0%92._%D0%A1%D1%82%D1%80%D0%B8%D0%B6%D0%BE%D0%B2%29/%D0%93%D1%80%D1%83%D0%BF%D0%BF%D0%B0_274,_%D0%BE%D1%81%D0%B5%D0%BD%D1%8C_2025) | [Spring 2026](http://www.machinelearning.ru/wiki/index.php?title=%D0%91%D0%B0%D0%B9%D0%B5%D1%81%D0%BE%D0%B2%D1%81%D0%BA%D0%B8%D0%B9_%D0%B2%D1%8B%D0%B1%D0%BE%D1%80_%D0%BC%D0%BE%D0%B4%D0%B5%D0%BB%D0%B5%D0%B9_II_%28%D1%82%D0%B5%D0%BE%D1%80%D0%B8%D1%8F_%D0%B8_%D0%BF%D1%80%D0%B0%D0%BA%D1%82%D0%B8%D0%BA%D0%B0,_%D0%90.%D0%90._%D0%90%D0%B4%D1%83%D0%B5%D0%BD%D0%BA%D0%BE,_%D0%9A.%D0%94._%D0%AF%D0%BA%D0%BE%D0%B2%D0%BB%D0%B5%D0%B2,_%D0%92.%D0%92._%D0%A1%D1%82%D1%80%D0%B8%D0%B6%D0%BE%D0%B2%29/%D0%93%D1%80%D1%83%D0%BF%D0%BF%D0%B0_274,_%D0%B2%D0%B5%D1%81%D0%BD%D0%B0_2026) |
| 2024/25 | [Fall 2024](http://www.machinelearning.ru/wiki/index.php?title=%D0%91%D0%B0%D0%B9%D0%B5%D1%81%D0%BE%D0%B2%D1%81%D0%BA%D0%B8%D0%B9_%D0%B2%D1%8B%D0%B1%D0%BE%D1%80_%D0%BC%D0%BE%D0%B4%D0%B5%D0%BB%D0%B5%D0%B9_%28%D1%82%D0%B5%D0%BE%D1%80%D0%B8%D1%8F_%D0%B8_%D0%BF%D1%80%D0%B0%D0%BA%D1%82%D0%B8%D0%BA%D0%B0,_%D0%90.%D0%90._%D0%90%D0%B4%D1%83%D0%B5%D0%BD%D0%BA%D0%BE,_%D0%9A.%D0%94._%D0%AF%D0%BA%D0%BE%D0%B2%D0%BB%D0%B5%D0%B2,_%D0%92.%D0%92._%D0%A1%D1%82%D1%80%D0%B8%D0%B6%D0%BE%D0%B2%29/%D0%93%D1%80%D1%83%D0%BF%D0%BF%D0%B0_174,_%D0%BE%D1%81%D0%B5%D0%BD%D1%8C_2024) | [Spring 2025](http://www.machinelearning.ru/wiki/index.php?title=%D0%91%D0%B0%D0%B9%D0%B5%D1%81%D0%BE%D0%B2%D1%81%D0%BA%D0%B8%D0%B9_%D0%B2%D1%8B%D0%B1%D0%BE%D1%80_%D0%BC%D0%BE%D0%B4%D0%B5%D0%BB%D0%B5%D0%B9_II_%28%D1%82%D0%B5%D0%BE%D1%80%D0%B8%D1%8F_%D0%B8_%D0%BF%D1%80%D0%B0%D0%BA%D1%82%D0%B8%D0%BA%D0%B0,_%D0%90.%D0%90._%D0%90%D0%B4%D1%83%D0%B5%D0%BD%D0%BA%D0%BE,_%D0%92.%D0%92._%D0%A1%D1%82%D1%80%D0%B8%D0%B6%D0%BE%D0%B2%29/%D0%93%D1%80%D1%83%D0%BF%D0%BF%D0%B0_174,_%D0%B2%D0%B5%D1%81%D0%BD%D0%B0_2025) |
| 2023/24 | [Fall 2023](http://www.machinelearning.ru/wiki/index.php?title=%D0%91%D0%B0%D0%B9%D0%B5%D1%81%D0%BE%D0%B2%D1%81%D0%BA%D0%B8%D0%B9_%D0%B2%D1%8B%D0%B1%D0%BE%D1%80_%D0%BC%D0%BE%D0%B4%D0%B5%D0%BB%D0%B5%D0%B9_%28%D1%82%D0%B5%D0%BE%D1%80%D0%B8%D1%8F_%D0%B8_%D0%BF%D1%80%D0%B0%D0%BA%D1%82%D0%B8%D0%BA%D0%B0,_%D0%90.%D0%90._%D0%90%D0%B4%D1%83%D0%B5%D0%BD%D0%BA%D0%BE,_%D0%92.%D0%92._%D0%A1%D1%82%D1%80%D0%B8%D0%B6%D0%BE%D0%B2%29/%D0%93%D1%80%D1%83%D0%BF%D0%BF%D0%B0_074,_%D0%BE%D1%81%D0%B5%D0%BD%D1%8C_2023) | [Spring 2024](http://www.machinelearning.ru/wiki/index.php?title=%D0%91%D0%B0%D0%B9%D0%B5%D1%81%D0%BE%D0%B2%D1%81%D0%BA%D0%B8%D0%B9_%D0%B2%D1%8B%D0%B1%D0%BE%D1%80_%D0%BC%D0%BE%D0%B4%D0%B5%D0%BB%D0%B5%D0%B9_II_%28%D1%82%D0%B5%D0%BE%D1%80%D0%B8%D1%8F_%D0%B8_%D0%BF%D1%80%D0%B0%D0%BA%D1%82%D0%B8%D0%BA%D0%B0,_%D0%90.%D0%90._%D0%90%D0%B4%D1%83%D0%B5%D0%BD%D0%BA%D0%BE,_%D0%92.%D0%92._%D0%A1%D1%82%D1%80%D0%B8%D0%B6%D0%BE%D0%B2%29/%D0%93%D1%80%D1%83%D0%BF%D0%BF%D0%B0_074,_%D0%B2%D0%B5%D1%81%D0%BD%D0%B0_2024) |
| 2022/23 | [Fall 2022](http://www.machinelearning.ru/wiki/index.php?title=%D0%91%D0%B0%D0%B9%D0%B5%D1%81%D0%BE%D0%B2%D1%81%D0%BA%D0%B8%D0%B9_%D0%B2%D1%8B%D0%B1%D0%BE%D1%80_%D0%BC%D0%BE%D0%B4%D0%B5%D0%BB%D0%B5%D0%B9_%28%D1%82%D0%B5%D0%BE%D1%80%D0%B8%D1%8F_%D0%B8_%D0%BF%D1%80%D0%B0%D0%BA%D1%82%D0%B8%D0%BA%D0%B0,_%D0%90.%D0%90._%D0%90%D0%B4%D1%83%D0%B5%D0%BD%D0%BA%D0%BE,_%D0%92.%D0%92._%D0%A1%D1%82%D1%80%D0%B8%D0%B6%D0%BE%D0%B2%29/%D0%93%D1%80%D1%83%D0%BF%D0%BF%D0%B0_974,_%D0%BE%D1%81%D0%B5%D0%BD%D1%8C_2022) | [Spring 2023](http://www.machinelearning.ru/wiki/index.php?title=%D0%91%D0%B0%D0%B9%D0%B5%D1%81%D0%BE%D0%B2%D1%81%D0%BA%D0%B8%D0%B9_%D0%B2%D1%8B%D0%B1%D0%BE%D1%80_%D0%BC%D0%BE%D0%B4%D0%B5%D0%BB%D0%B5%D0%B9_II_%28%D1%82%D0%B5%D0%BE%D1%80%D0%B8%D1%8F_%D0%B8_%D0%BF%D1%80%D0%B0%D0%BA%D1%82%D0%B8%D0%BA%D0%B0,_%D0%90.%D0%90._%D0%90%D0%B4%D1%83%D0%B5%D0%BD%D0%BA%D0%BE,_%D0%92.%D0%92._%D0%A1%D1%82%D1%80%D0%B8%D0%B6%D0%BE%D0%B2%29/%D0%93%D1%80%D1%83%D0%BF%D0%BF%D0%B0_974,_%D0%B2%D0%B5%D1%81%D0%BD%D0%B0_2023) |
| 2021/22 | [Fall 2021](http://www.machinelearning.ru/wiki/index.php?title=%D0%91%D0%B0%D0%B9%D0%B5%D1%81%D0%BE%D0%B2%D1%81%D0%BA%D0%B8%D0%B9_%D0%B2%D1%8B%D0%B1%D0%BE%D1%80_%D0%BC%D0%BE%D0%B4%D0%B5%D0%BB%D0%B5%D0%B9_%28%D1%82%D0%B5%D0%BE%D1%80%D0%B8%D1%8F_%D0%B8_%D0%BF%D1%80%D0%B0%D0%BA%D1%82%D0%B8%D0%BA%D0%B0,_%D0%90.%D0%90._%D0%90%D0%B4%D1%83%D0%B5%D0%BD%D0%BA%D0%BE,_%D0%92.%D0%92._%D0%A1%D1%82%D1%80%D0%B8%D0%B6%D0%BE%D0%B2%29/%D0%93%D1%80%D1%83%D0%BF%D0%BF%D0%B0_874,_%D0%BE%D1%81%D0%B5%D0%BD%D1%8C_2021) | [Spring 2022](http://www.machinelearning.ru/wiki/index.php?title=%D0%91%D0%B0%D0%B9%D0%B5%D1%81%D0%BE%D0%B2%D1%81%D0%BA%D0%B8%D0%B9_%D0%B2%D1%8B%D0%B1%D0%BE%D1%80_%D0%BC%D0%BE%D0%B4%D0%B5%D0%BB%D0%B5%D0%B9_II_%28%D1%82%D0%B5%D0%BE%D1%80%D0%B8%D1%8F_%D0%B8_%D0%BF%D1%80%D0%B0%D0%BA%D1%82%D0%B8%D0%BA%D0%B0,_%D0%90.%D0%90._%D0%90%D0%B4%D1%83%D0%B5%D0%BD%D0%BA%D0%BE,_%D0%92.%D0%92._%D0%A1%D1%82%D1%80%D0%B8%D0%B6%D0%BE%D0%B2%29/%D0%93%D1%80%D1%83%D0%BF%D0%BF%D0%B0_874,_%D0%B2%D0%B5%D1%81%D0%BD%D0%B0_2022) |
| 2020/21 | [Fall 2020](http://www.machinelearning.ru/wiki/index.php?title=%D0%91%D0%B0%D0%B9%D0%B5%D1%81%D0%BE%D0%B2%D1%81%D0%BA%D0%B8%D0%B9_%D0%B2%D1%8B%D0%B1%D0%BE%D1%80_%D0%BC%D0%BE%D0%B4%D0%B5%D0%BB%D0%B5%D0%B9_%28%D1%82%D0%B5%D0%BE%D1%80%D0%B8%D1%8F_%D0%B8_%D0%BF%D1%80%D0%B0%D0%BA%D1%82%D0%B8%D0%BA%D0%B0,_%D0%90.%D0%90._%D0%90%D0%B4%D1%83%D0%B5%D0%BD%D0%BA%D0%BE,_%D0%92.%D0%92._%D0%A1%D1%82%D1%80%D0%B8%D0%B6%D0%BE%D0%B2%29/%D0%93%D1%80%D1%83%D0%BF%D0%BF%D0%B0_774,_%D0%BE%D1%81%D0%B5%D0%BD%D1%8C_2020) | — |
| 2019/20 | [Fall 2019](http://www.machinelearning.ru/wiki/index.php?title=%D0%91%D0%B0%D0%B9%D0%B5%D1%81%D0%BE%D0%B2%D1%81%D0%BA%D0%B8%D0%B9_%D0%B2%D1%8B%D0%B1%D0%BE%D1%80_%D0%BC%D0%BE%D0%B4%D0%B5%D0%BB%D0%B5%D0%B9_%28%D1%82%D0%B5%D0%BE%D1%80%D0%B8%D1%8F_%D0%B8_%D0%BF%D1%80%D0%B0%D0%BA%D1%82%D0%B8%D0%BA%D0%B0,_%D0%90.%D0%90._%D0%90%D0%B4%D1%83%D0%B5%D0%BD%D0%BA%D0%BE,_%D0%92.%D0%92._%D0%A1%D1%82%D1%80%D0%B8%D0%B6%D0%BE%D0%B2%29/%D0%93%D1%80%D1%83%D0%BF%D0%BF%D0%B0_674,_%D0%BE%D1%81%D0%B5%D0%BD%D1%8C_2019) | — |
