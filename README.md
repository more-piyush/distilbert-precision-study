# Does low precision regularize, and when does pure 16-bit training break?

Deep Learning Project 3 (Fall 2026). Fine-tunes DistilBERT on IMDb sentiment in nine
precision modes with matched seeds.

Motivation: Raschka's article
[Accelerating LLMs with Mixed-Precision Techniques](https://sebastianraschka.com/blog/2023/llm-mixed-precision-copy.html)
reports 89.92% test accuracy in float32 and 92.15% in float16 mixed precision, and suggests that low
precision regularizes. It shows no repeat seeds. We test whether that gap survives them.

| Mode | Weights stored in | Matrix multiplies | Adam moments | Purpose |
|---|---|---|---|---|
| `fp32` | float32 | float32 (TF32 off) | float32 | baseline |
| `fp16-mixed` | float32 | float16, loss scaling | float32 | the article's claim |
| `bf16-mixed` | float32 | bfloat16 | float32 | the article's claim |
| `bf16-true` | bfloat16, rounded to nearest | bfloat16 | float32 | are small updates lost? |
| `bf16-sr` | bfloat16, stochastic rounding | bfloat16 | float32 | fix 1 |
| `bf16-master` | bfloat16 + float32 copy | bfloat16 | float32 | fix 2 |
| `fp16-true` | float16 | float16 | float32 | isolates the cause of divergence |
| `bf16-naive` | bfloat16 | bfloat16 | bfloat16 | `torch.optim.Adam` on a bfloat16 model |
| `fp16-naive` | float16 | float16 | float16 | `torch.optim.Adam` on a float16 model |

## Results
180 runs on NVIDIA A100 40 GB GPUs (`results/full`); figures and tables are in `figures/`.

| 10,000 reviews, learning rate 5e-5 | Accuracy minus float32 (95% CI) | Seeds | Speedup | Peak GB |
|---|---|---|---|---|
| `fp16-mixed` | +0.13 [-0.70, +0.95] | 10 | 3.6x | 2.21 |
| `bf16-mixed` | +0.25 [-0.04, +0.53] | 10 | 3.7x | 2.21 |
| `bf16-true` | +0.96 [+0.67, +1.26] | 10 | 4.3x | 1.69 |
| `bf16-sr` | +0.22 [-0.18, +0.62] | 10 | 4.0x | 1.69 |
| `bf16-master` | -0.02 [-0.62, +0.57] | 10 | 4.4x | 1.96 |

At small learning rates pure bfloat16 collapses (54.4% at 2e-6, against 88.5% for float32), while both fixes match
float32. With each mode's learning rate chosen on validation data, the +0.96 gain shrinks to +0.15 [-0.25, +0.56].

![Learning-rate sweep](figures/fig2_learning_rate.png)

`python figures.py` regenerates all figures and tables from the saved results, without a GPU.
`python rounding_check.py` reproduces the rounding and float16 Adam checks (run `prepare_data.py` first).

float32: 88.8% accuracy, 75.9 ms per step, 2.59 GB. Speedup is per training step.

## Protocol
- Default: 10,000 training reviews, 256 tokens, 2 epochs, batch 16, Adam at a constant 5e-5, no weight decay.
- Sweeps: learning rates 2e-6 to 5e-5, and 1,000 to 20,000 training reviews (5 seeds each).
- 2,500 validation reviews held out of IMDb's training set. Test accuracy uses 10,000 IMDb test reviews
  and is computed once, after the last epoch. Nothing is selected on it.
- Within a seed, all modes share initial weights, training subset and batch order. Dropout masks
  may differ between dtypes, and GPU runs are not bit-reproducible: repeating a seed moved accuracy by
  0.2 points at the median and 1.5 at most.
- Final weights are also evaluated in float32, to separate effects on training from effects on inference.
- "Unchanged" is the share of non-embedding weights that a step leaves exactly as they were.
  Under nearest rounding those updates are lost. Under stochastic rounding they are not lost on
  average: a few weights take a full-size jump instead of all of them taking a tiny one.
- Speed excludes warm-up, validation and diagnostic steps.

## Run on NYU HPC
1. On the laptop: `python hpc/pack.py`, which writes `p3_code.zip`.
2. Open a CPU Jupyter session (partition `interactive`), upload the zip, then in a terminal:
   ```bash
   mkdir -p /scratch/$USER/dl-p3/code && cd /scratch/$USER/dl-p3/code
   python3 -m zipfile -e ~/p3_code.zip .
   bash hpc/setup.sh          # environment, IMDb, DistilBERT
   bash hpc/submit_pilot.sh   # 15 runs in three A100 jobs
   bash hpc/submit_full.sh    # 180 runs in nine A100 jobs, about 40 minutes
   squeue -u $USER
   ```
3. When the jobs finish: `/scratch/$USER/dl-p3/venv/bin/python analyze.py results/pilot`, and
   `figures.py` for the full experiment's figures and tables.

If a job failed, run its submit script again: finished runs are skipped.

## Run anywhere else
Needs a CUDA GPU with bfloat16 support (Ampere or newer).
```bash
pip install -r requirements.txt
python tests/test_precision.py
python prepare_data.py
python train.py --modes fp32 fp16-mixed bf16-mixed --seeds 0 1
python analyze.py results/pilot
```
Quick check without IMDb: `python prepare_data.py --synthetic --max-len 64 --out data/synthetic`, then
`python train.py --data data/synthetic --out results/smoke --n-train 128 --n-test 128 --epochs 1 --log-every 2`.

## Files
| Path | Contents |
|---|---|
| `precision.py` | precision modes, stochastic rounding, Adam with configurable weight storage |
| `train.py`, `prepare_data.py` | training and evaluation; data download, splits and tokenization |
| `figures.py`, `analyze.py`, `rounding_check.py` | report figures and statistics; quick summary; mechanism check |
| `tests/` | correctness tests |
| `hpc/` | Slurm setup and job scripts |
| `results/pilot`, `results/full` | one JSON (settings, metrics, training log) and one NPZ (per-review correctness) per run |
| `figures/` | figures and tables used in the report |

## Acknowledgments
The question was inspired by the article above. The use of AI tools is described in the project report.
