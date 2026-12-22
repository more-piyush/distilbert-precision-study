"""Why pure 16-bit weights stop moving:  python rounding_check.py   (CPU, needs data/<any>/model)

Part 1: share of DistilBERT's pretrained non-embedding weights that would not change if every
weight received a full-size Adam update of +-lr. Real updates are usually smaller than lr.
Part 2: one step of torch.optim.Adam on a float16 weight, for gradients of different sizes.
"""
import glob
import torch
from safetensors.torch import load_file

path = sorted(glob.glob("data/*/model/model.safetensors"))[0]
w = torch.cat([v.float().flatten() for k, v in load_file(path).items() if "embeddings" not in k and "vocab_" not in k])
print(f"{len(w):,} weights, median |w| = {w.abs().median():.4f}")
sign = torch.where(torch.rand(len(w), generator=torch.Generator().manual_seed(0)) < .5, -1.0, 1.0)
for dtype in (torch.bfloat16, torch.float16):
    s = w.to(dtype)
    for lr in (2e-6, 5e-6, 2e-5, 5e-5):
        stuck = ((s.float() + sign * lr).to(dtype) == s).float().mean().item()
        print(f"  {str(dtype):15s} lr {lr:g}: {100 * stuck:.1f}% unchanged by a full-size update")
for eps in (1e-8, 1e-4):
    for g in (1e-2, 1e-4, 0.0):
        p = torch.nn.Parameter(torch.ones(1, dtype=torch.float16)); p.grad = torch.full_like(p, g)
        torch.optim.Adam([p], lr=5e-5, eps=eps).step()
        print(f"  float16 torch.optim.Adam, eps {eps:g}, gradient {g:g}: weight 1 -> {p.item()}")
