# Teaching Arithmetic to Small Transformers — Reproduction

A reduced-compute reproduction of the output-format ablation in Figure 8 (left) of **Teaching Arithmetic to Small Transformers** (Lee et al., ICLR 2024), for the HSE research seminar *Number Theoretic and Algebraic Methods in Data Analysis*.

## Research question

Does reversing the order of answer digits improve the sample efficiency of a small autoregressive Transformer trained from scratch on addition?

| Format | Example |
| --- | --- |
| Plain | `$587+648=1235$` |
| Reverse | `$587+648=5321$` |

Reversed answers align generation with the digit-wise addition algorithm, which propagates carries from least to most significant digits. Both conditions use identical delimiters, training pairs, architecture, and matched initialization seeds.

## Repository structure

```text
.
├── arithmetic_cuda.py       # Standalone experiment
├── arithmetic_cuda.ipynb    # Notebook version
├── README.md
└── .gitignore
```

## Setup

Requires an NVIDIA CUDA GPU (target: RTX A6000 / RTX 6000), a compatible NVIDIA driver, Python 3.10+ and a CUDA-enabled PyTorch 2.x installation. Install PyTorch using the instructions at <https://pytorch.org/get-started/locally/> for your environment.

```bash
python -m venv .venv
source .venv/bin/activate
# Install CUDA-enabled PyTorch first, then:
python -m pip install numpy pandas matplotlib
python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
```

## Run

```bash
MPLBACKEND=Agg python -u arithmetic_cuda.py 2>&1 | tee train.log
```

For overnight runs, use `tmux new -s arithmetic` before launching the command. Detach with `Ctrl+B`, then `D`; reconnect with `tmux attach -t arithmetic`.

Alternatively, install `jupyterlab`, open `arithmetic_cuda.ipynb`, and execute its cells in order on a CUDA-enabled kernel.

## Experimental protocol

| Setting | Value |
| --- | --- |
| Operands | Integers 0–999 |
| Training examples | 3,000; 2,000; 5,000 (run in this order) |
| Seeds | 0, 1 |
| Architecture | Decoder-only GPT, 6 layers, 6 heads, width 384 (~10.6M parameters) |
| Tokenization | Character-level |
| Objective | Causal next-token cross-entropy |
| Optimizer | AdamW, cosine learning-rate schedule with warmup |
| Updates per model | 5,000 |
| Batch / context | 64 / 64 tokens |
| Validation / test | 512 / 10,000 examples |
| Primary metric | Exact-match autoregressive answer accuracy |

Training sets are nested and use structured sampling by operand length and carry count. Validation and test pairs exclude the master training pool and its swapped operand pairs. Data are generated locally; no external dataset or pretrained checkpoint is required.

The full sweep comprises 12 models. To run a smaller experiment, set `SEEDS = [0]` and/or `SIZES = [3000]` at the top of the script (or notebook). Completed runs are skipped on restart; interrupted runs restart from scratch. Use a new `OUT` directory when changing the training configuration to avoid mixing incompatible results.

## Results

Outputs are written to `cuda_results/`:

| File | Description |
| --- | --- |
| `config.json` | Environment and experiment settings |
| `train_*.csv`, `val.csv`, `test.csv` | Dataset splits |
| `results.csv` | Per-run accuracy, runtime and carry-specific accuracy |
| `paired_differences.csv` | Reverse minus plain accuracy in percentage points |
| `mean_accuracy_pct.csv`, `sd_accuracy_pct.csv` | Aggregate statistics over completed matched pairs |
| `accuracy.png` | Comparison with approximate Figure 8 reference values |
| `learning_curves.png` | Validation accuracy over training steps |
| `<size>_<format>_<seed>/` | Model weights, predictions, learning curve and run summary |

Plots and paired statistics are updated after each completed pair. With one seed, between-seed standard deviation is undefined; do not interpret a missing error bar as zero uncertainty.

## Scope and limitations

This is a reduced-compute reproduction, not an exact replication. Compared with the paper, the batch and context sizes are smaller (16 times fewer tokens per update), the holdout policy is stricter, and decoding details differ. Paper reference points are approximate readings from Figure 8, not author-provided raw measurements. High accuracy on held-out operands does not establish length generalization or prove that the model learned a general addition algorithm.

The code was smoke-tested with a reduced CPU configuration; full-scale CUDA convergence must be established by running the experiment. No full-scale accuracy results are claimed here.

## References

- Lee, N., Sreenivasan, K., Lee, J. D., Lee, K., & Papailiopoulos, D. (2024). *Teaching Arithmetic to Small Transformers*. ICLR 2024. [Paper](https://openreview.net/forum?id=dsUB4bst9S).
- [Official implementation](https://github.com/lee-ny/teaching_arithmetic).

This repository is an independent educational reproduction, not the authors' official implementation.
