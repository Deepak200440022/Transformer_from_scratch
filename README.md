# Transformer from Scratch — Japanese → English Translation

A from-scratch encoder–decoder Transformer trained on the JESC corpus to translate Japanese subtitles into English.

[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A52.15-orange.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Architecture

The model is a standard encoder–decoder Transformer, implemented module by module in
`model.py` (no `nn.Transformer` shortcuts):

```mermaid
flowchart LR
    subgraph enc ["Encoder (× N blocks)"]
        direction TB
        E_IN["Source tokens"] --> E_EMB["Token embedding<br/>(× √d_model)"]
        E_EMB --> E_PE["+ Sinusoidal<br/>positional encoding"]
        E_PE --> E_MHA["Masked<br/>multi-head<br/>self-attention"]
        E_MHA --> E_FF["Feed forward<br/>(d_model → d_ff → d_model)"]
        E_MHA -. "residual + pre-norm" .-> E_MHA
        E_FF -. "residual + pre-norm" .-> E_FF
    end

    subgraph dec ["Decoder (× N blocks)"]
        direction TB
        D_IN["Target tokens<br/>(shifted right)"] --> D_EMB["Token embedding<br/>(× √d_model)"]
        D_EMB --> D_PE["+ Sinusoidal<br/>positional encoding"]
        D_PE --> D_MHA1["Masked<br/>multi-head<br/>self-attention"]
        D_MHA1 --> D_XATT["Multi-head<br/>cross-attention"]
        D_XATT --> D_FF2["Feed forward<br/>(d_model → d_ff → d_model)"]
        D_MHA1 -. "residual + pre-norm" .-> D_MHA1
        D_XATT -. "residual + pre-norm" .-> D_XATT
        D_FF2 -. "residual + pre-norm" .-> D_FF2
    end

    E_PE --> D_XATT
    D_FF2 --> PROJ["Linear projection<br/>+ log-softmax"]
    PROJ --> OUT["Token log-probabilities"]
```

Each sublayer is wrapped in a pre-norm residual connection
(`x + dropout(sublayer(LayerNorm(x)))`); the encoder and decoder stacks end with a
final layer normalization. The design follows
["Attention Is All You Need"](https://arxiv.org/abs/1706.03762) (Vaswani et al., 2017) —
this diagram is my own simplification, not the figure from the paper.

## Model details

| Component | Value |
|---|---|
| Encoder blocks | 8 |
| Decoder blocks | 8 |
| d_model | 512 |
| Attention heads | 8 |
| d_ff | 2048 |
| Dropout | 0.1 |
| Residual blocks | Pre-norm (`x + dropout(sublayer(norm(x)))`) |
| Layer normalization | Custom implementation (`LayerNormalization` in `model.py`, eps 1e-6, learnable scale/shift) |
| Positional encoding | Sinusoidal (sin/cos, buffer, not learned) |
| Attention | `torch.nn.functional.scaled_dot_product_attention` |
| Parameter init | Xavier-uniform on all matrices |
| Parameters | ~83.4M (83,402,452, verified against `build_transformer` with vocab 16000/16000) |
| seq_len | 64 |

**Tokenizers** (separate for each language, built once by `get_or_build_tokenizer` in
`train.py` and cached as `tokenizer_ja.json` / `tokenizer_en.json`):

- Algorithm: Unigram, vocab size 16000
- Normalizer: NFKC; pre-tokenizer: Metaspace (with matching decoder)
- Special tokens: `[UNK]`, `[PAD]`, `[SOS]`, `[EOS]`

Both tokenizer files are ~1 MB and are tracked in the repository.

## Data

**JESC** (Japanese-English Subtitle Corpus), a Hugging Face mirror loaded with
`load_dataset("nntsuzu/JESC")["train"]`.

> Pryzant, Chung, Jurafsky, Britz. ["JESC: Japanese-English Subtitle Corpus"](https://nlp.stanford.edu/projects/jesc/), 2018, [arXiv:1710.10639](https://arxiv.org/abs/1710.10639)

The data is **not** included in this repo. Export it to the JSONL files that
`get_ds` (in `train.py`) reads by running:

```bash
python model_downlaod.py   # yes, the filename has a typo; it writes ./jesc_train.jsonl and ./jesc_test.jsonl
```

That script deduplicates by Japanese source, splits off a 2000-sentence test set
(seed 42), and writes both files. At training time, `get_ds` carves a further
2000-sentence validation split out of the train file (seed 42).

Dataset license: the [official JESC page](https://nlp.stanford.edu/projects/jesc/) and the HF
dataset card both say only "a Creative Commons (CC) license" without naming the variant.
The HF mirror's metadata tags it `cc-by-4.0`, while third-party cards citing JESC claim
CC-BY-SA-4.0 — so treat the exact license as unconfirmed and check the official page and
HF dataset card before redistributing.

## Training setup

| Setting | Value |
|---|---|
| Optimizer | Adam (`lr` 1e-3 — written as `10e-4` in `config.py` — `eps` 1e-9) |
| Loss | Cross-entropy, label smoothing 0.1, `[PAD]` ignored |
| Batch size | 64 |
| Precision | bf16 autocast + TF32 matmul/cudnn |
| Dataloader | 8 workers, `pin_memory`, `persistent_workers`, `prefetch_factor=4` |
| Epochs (config) | 30 |
| Epochs trained | 30 |
| Hardware | Single NVIDIA GPU (cloud) |

After training, a test pass over 500 samples is run automatically.

## Results

Test set (2000 sentences, beam size 3, `torchmetrics` BLEUScore / WordErrorRate / CharErrorRate):

| Metric | Full test set (2000) | 500-sample run |
|---|---|---|
| BLEU | 0.1159 (11.6 on a 0–100 scale) | 0.1167 |
| WER | 0.8174 | 0.8023 |
| CER | 0.6224 | 0.6116 |

These numbers look bad, and they partly are — but the metrics understate the model:

- JESC references are loose subtitle translations, often rephrased or shortened relative to the source.
- Some sentence pairs are misaligned in the corpus.
- Exact-match word/char metrics count a correct paraphrase as an error; BLEU 11.6 here is within the normal range for ja→en on JESC with a small training budget.

This is an **educational model, not production quality**.

## Example translations

| Source | Reference | Prediction | Comment |
|---|---|---|---|
| 新しい番号が出た。 | we have a new number. | we have a new number. | good |
| 中国の箱の中にいるとは、思えない。 | the more i'm no longer in that chinese box. | i don't think he's in the chinese box. | paraphrase |
| 彼が暗号の鍵に使う、聖書を見つけた。 | i... i found the beale cipher, the bible. | i found the bible he uses to code the code. | rare name wrong |
| ああ、そうだよ、ダゴバだ。 | ] yep, that's it. dagobah. | oh, yeah, dougoba. | rare name wrong |
| しかしハントも賢いからね、病院にいる間に、病院にいる間に。 | but he's a clever guy and he's used his time well while i was lying halfdead in hospital while i was lying halfdead in hospital to win some points. | but hunt was smart while he was in the hospital. | truncated long sentence |

## Optimizations and what I learned

The first version trained at ~3.5 s/iteration and the GPU was mostly idle. Profiling the
training loop with timers showed why: **2.68 s/batch waiting on the dataloader vs 0.51 s
of actual compute** — the GPU was idle ~84% of the time. Fixes, roughly in order of impact:

- **Dataloader**: `num_workers=8`, `pin_memory=True`, `persistent_workers=True`,
  `prefetch_factor=4` (plus pre-tokenizing and caching tensors in `BilingualDataset.__init__`).
  Training went from ~3.5 s/it to ~0.45 s/it — about **7×**.
- **seq_len 350 → 64**: the maximum real tokenized lengths were 94/109 and most sentences
  are ~15 tokens, so 64 covers the bulk of the data with far less padding.
- **Mixed precision**: bf16 autocast + TF32 matmuls.
- **Kernel**: `scaled_dot_product_attention` instead of the manual matmul–mask–softmax–matmul version.
- **Sync removal**: dropped per-step `.item()`/flush calls that forced device syncs
  (loss is now logged only every 100 steps).

Planned next: dynamic padding, pre-tokenization as a separate offline step, a length
penalty for beam search, and learning-rate warmup.

Bugs found and fixed along the way:

- `Transformer.encoder` / `Transformer.decoder` method names shadowed the submodule attributes (renamed to `encode` / `decode`).
- Wrong top-k index used when expanding candidates in beam search.
- Encoder input ended with `[SOS]` instead of `[EOS]`.
- Resume code didn't load the model weights (only optimizer state).

## Beam search

`beam_search_decoder` (in `train.py`) keeps the `beam_size` best partial sequences by
summed log-probability, expanding each with its top-k next tokens each step and stopping
when the beam is all-`[EOS]` or hits `seq_len`. `beam_size=1` is plain greedy decoding.
As with any beam search over summed log-probs, it has a short-output bias — outputs tend
to be shorter than references. A length penalty is a known improvement I haven't added.

## Usage

Install dependencies (Python 3.12):

```bash
pip install -r requirements.txt
```

Prepare the data (writes `jesc_train.jsonl` / `jesc_test.jsonl`, see Data section):

```bash
python model_downlaod.py
```

Train (30 epochs, then a 500-sample test pass; checkpoints saved to `weights/` each epoch):

```bash
python train.py
```

Test (loads `weights/model_29.pt`, beam size 3, full 2000-sentence test set; the
`main()` in `test.py` takes `epoch`, `beam_size` and `max_samples` arguments):

```bash
python test.py
```

> Note: `test.py` builds the checkpoint path from `config.py` as `weights/model_29.pt`.
> My final checkpoint on disk is currently named `model_29.ptrom` — rename it to
> `model_29.pt` (or adjust the path) before running `test.py`.

Resume from a checkpoint: set `"preload"` in `config.py` to the epoch string, e.g.
`"preload": "29"`, then run `python train.py` again — model weights, optimizer state
and the global step are restored from `weights/model_29.pt`.

Configuration keys (see `config.py`):

| Key | Value | Meaning |
|---|---|---|
| `batch_size` | 64 | Training batch size |
| `num_epoches` | 30 | Total epochs (yes, the typo is in the code) |
| `lr` | `10e-4` | Adam learning rate (= 1e-3) |
| `seq_len` | 64 | Max sequence length |
| `d_model` | 512 | Model dimension |
| `lang_src` / `lang_target` | `"ja"` / `"en"` | Language pair |
| `model_folder` | `"weights"` | Checkpoint directory |
| `model_basename` | `"model_"` | Checkpoint filename prefix |
| `preload` | `None` | Epoch string to resume from, e.g. `"29"` |
| `tokenizer_file` | `"tokenizer_{0}.json"` | Tokenizer file pattern |
| `experiment_name` | `"runs/tmodel"` | (Unused — TensorBoard logging is commented out) |

TensorBoard logging exists but is commented out; install `tensorboard` and re-enable the
`SummaryWriter` calls if you want it.

## Weights

Status: not released yet. A release bundle (`model_final.pt` — bare state dict with
optimizer state stripped, ~319 MB, plus tokenizers, `model.py`, `config.json` and a
standalone `inference.py`) is prepared locally for upload.

<!-- TODO: link to Hugging Face repo, or "not released" -->

Full checkpoints in `weights/` are ~1 GB each because they include optimizer state. Only
the final-epoch checkpoint is kept. To strip a checkpoint down to a bare model:

```python
import torch
state = torch.load("weights/model_29.pt", map_location="cpu")
torch.save(state["model_state_dict"], "model.pt")   # ~330 MB
```

Load the bare state dict into a fresh model:

```python
from config import get_config
from model import build_transformer

config = get_config()
model = build_transformer(16000, 16000, config["seq_len"], config["seq_len"], config["d_model"])
model.load_state_dict(torch.load("model.pt", map_location="cpu"))
```

## Limitations

- Noisy, loosely aligned subtitle data.
- Rare names (Dagobah, Beale cipher, …) come out wrong — the 16k unigram vocab fragments them.
- Sentences longer than `seq_len` are truncated, losing the tail.
- Learning rate not tuned; single fixed schedule with no warmup or decay.
- Small training budget (30 epochs, ~64-token sequences).
- No length penalty in beam search, so outputs skew short.

## Credits and license

Built following Umar Jamil's
["Coding a Transformer from scratch on PyTorch, with full explanation, training and inference"](https://www.youtube.com/watch?v=ISNdQcPhsts)
(2023; companion code: [hkproj/pytorch-transformer](https://github.com/hkproj/pytorch-transformer)),
then extended with beam search, a standalone test pipeline, pre-tokenized caching, and
the training optimizations above.

Architecture follows ["Attention Is All You Need"](https://arxiv.org/abs/1706.03762) —
Ashish Vaswani et al., 2017.

Code license: [MIT](LICENSE).
