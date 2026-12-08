### About

The course provides a comprehensive overview of modern deep learning: from the multilayer perceptron and backpropagation to large language, diffusion, and multimodal models.
Every week has a lecture and a seminar; at the seminars, the models are implemented in PyTorch.

Lecture slides, seminar notebooks, recordings, and homeworks are in the [tables below](#materials); current grades are in the [grades sheet]({{ site.data.courses.deep_learning.grades }}).
Class times are in the [schedule]({{ site.baseurl }}/education).

### Topics

- **Introduction to neural networks:** MLP, backpropagation, initialization, optimization, regularization, CNN.
- **Natural language processing:** word embeddings, RNN, LSTM, attention, Transformer, LLM, fine-tuning, LoRA, RAG, agents.
- **Computer vision:** classification, object detection, segmentation, style transfer.
- **Generative models:** autoregressive models, VAE, GAN, diffusion models, flow matching, multimodal models (CLIP, BLIP, LLaVA, Qwen-VL).
- **Advanced topics:** reinforcement learning, deep learning theory, acceleration (quantization, pruning, distillation, KV-cache, Flash Attention).

### Materials

Notebooks open in the browser; next to each are the source `.ipynb` and a link to run it in Colab.

{% include course_materials.html course="deep_learning" part="weeks" %}

### Homeworks

{% include course_materials.html course="deep_learning" part="homeworks" %}

### Grading

| Component | Points |
| :-- | :-: |
| 14 in-class quizzes | 14 |
| 5 homeworks | 50 |
| Oral exam | 40 |
| **Maximum** | **104** |

Final grade: `min(round(points / 10), 10)`.
Current points are in the [grades sheet]({{ site.data.courses.deep_learning.grades }}).

### Prerequisites

- Probability theory and statistics
- Machine learning
- Python

### Previous Years

[2025](https://github.com/intsystems/Deep-Learning-Course/tree/course-2025),
[2024](https://github.com/intsystems/Deep-Learning-Course/tree/course-2024),
[2023](https://github.com/intsystems/Deep-Learning-Course/tree/course-2023),
[2022](https://github.com/intsystems/Deep-Learning-Course/tree/course-2022).
