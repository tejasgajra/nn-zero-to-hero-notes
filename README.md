# Neural Networks · Zero to Hero

**After Zero to Hero → [Training and inference systems roadmap](ROADMAP.md)** · A 24-week, project-based path through pretraining, CUDA, FlashAttention, KV caching, serving, distributed systems and DeepSeek-V4.1-Flash. Start with the [runnable KV-cache exercise](ROADMAP.md#start-here).

Independent study notes for [Andrej Karpathy’s course](https://karpathy.ai/zero-to-hero.html), followed by his GPT-2 reproduction walkthrough. Each article explains the implementation decisions. Open the linked notebooks for Karpathy’s original experiments. Times in section headings jump directly to the corresponding discussion.

| Lecture | Article | Original notebooks |
|---|---|---|
| 01 | [Micrograd — how a neural network learns](01-micrograd/Notes.md) | [Notebook 1](01-micrograd/micrograd_lecture_first_half_roughly.ipynb) · [Notebook 2](01-micrograd/micrograd_lecture_second_half_roughly.ipynb) |
| 02 | [Makemore 1 — a language model in a table](02-makemore-bigrams/Notes.md) | [Notebook](02-makemore-bigrams/makemore_part1_bigrams.ipynb) |
| 03 | [Makemore 2 — learning which characters behave alike](03-makemore-mlp/Notes.md) | [Notebook](03-makemore-mlp/makemore_part2_mlp.ipynb) |
| 04 | [Makemore 3 — why a network can start out confidently wrong](04-makemore-batchnorm/Notes.md) | [Notebook](04-makemore-batchnorm/makemore_part3_bn.ipynb) |
| 05 | [Makemore 4 — backpropagation by hand](05-makemore-backprop/Notes.md) | [Notebook](05-makemore-backprop/makemore_part4_backprop.ipynb) |
| 06 | [Makemore 5 — building a WaveNet-style hierarchy](06-makemore-wavenet/Notes.md) | [Notebook](06-makemore-wavenet/makemore_part5_cnn1.ipynb) |
| 07 | [Building GPT — how attention learns where to look](07-build-gpt/Notes.md) | [Notebook](07-build-gpt/gpt.ipynb) |
| 08 | [The GPT tokenizer — what the model actually reads](08-gpt-tokenizer/Notes.md) | [Notebook](08-gpt-tokenizer/tokenizer.ipynb) |
| 09 | [Reproducing GPT-2 — from checkpoint to training run](09-reproduce-gpt2/Notes.md) | [Notebook](09-reproduce-gpt2/play.ipynb) |

## Reading the lessons

Open **the article** for each topic. Start with an empty notebook or Python file and run its Python blocks in order. Each lesson introduces its own variables and gives worked examples before the larger model. The original notebooks alongside the articles are separate implementations. They often use different variable names, initialization choices and experimental cells.

- **01–03** build an automatic differentiation engine, learn a table of next-character probabilities and replace it with a model that shares features.
- **04–06** diagnose a difficult training run, derive the backward pass and build a hierarchy of increasingly long contexts.
- **07–09** develop causal attention, train a byte-pair tokenizer and reproduce the GPT-2 architecture with a small CPU exercise and a separate full-scale training path.

The longer makemore examples use up to 200,000 updates. For a first pass you can shorten the loops to see the shapes and control flow. Use the full schedule to compare losses. The final lesson defaults to a miniature reference model. You can leave the checkpoint download and multi-GPU launch for later.

## Getting started

Use a Python environment with JupyterLab. Install the packages needed for the chapter you’re reading. Run Jupyter from the repository root and open a notebook in its lecture folder.

```bash
python -m pip install jupyterlab torch numpy matplotlib graphviz
python -m pip install tiktoken regex sentencepiece "transformers==4.48.3"
python -m jupyter lab
```

- **Micrograd** also needs the Graphviz system program for drawing graphs. Read the two halves in order.
- **Makemore** uses [names.txt](https://raw.githubusercontent.com/karpathy/makemore/master/names.txt). Run the following once from the repository root to put the dataset next to each notebook.

```python
from pathlib import Path
from urllib.request import urlopen

data = urlopen("https://raw.githubusercontent.com/karpathy/makemore/master/names.txt").read()
for directory in Path(".").glob("0[2-6]-makemore-*"):
    (directory / "names.txt").write_bytes(data)
```

- **GPT and tokenization** use Karpathy’s linked Colab files. Some cells use shell commands, network downloads or accelerator settings. For lecture 07, save [Tiny Shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt) as `input.txt` in the working directory. The tokenizer comparisons download encoding data the first time they run.
- **GPT-2** uses a companion notebook alongside a separate training repository. The final log plot needs training results.

## Sources

The first eight topics follow the [official syllabus](https://github.com/karpathy/nn-zero-to-hero). Lecture 9 extends it with [build-nanogpt](https://github.com/karpathy/build-nanogpt). The notebooks are unmodified snapshots by Andrej Karpathy. Each article links its original source. The included MIT notice comes from the course repository. Separately sourced materials retain their upstream terms. The articles are independent teaching material based on the notebooks, lecture chapters and accompanying code. [Public transcript copies](https://huggingface.co/datasets/weege007/youtube_videos/tree/main/videos/AndrejKarpathy) helped check topic coverage. The worked examples include additional experiments and smaller versions designed to run locally.
