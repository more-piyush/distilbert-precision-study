"""Replicate the tutorial's fine-tuning run end to end, for several seeds, and extend it.

    python tutorial.py --modes fp32 fp16-mixed --seeds 123      # 123 is the tutorial's seed

The loop follows the tutorial's float32-regular.py step by step (Raschka 2023, LLM-finetuning-scripts,
conventional/distilbert-movie-review/mixed-precision-experiment), in plain PyTorch instead of Lightning Fabric:
  data      its exact split (prepare_tutorial_data.py): 35,000 / 5,000 / 10,000 reviews, padded to 512 tokens
  model     distilbert-base-uncased with eager attention, the only kind its Transformers 4.28 had
  seed      torch.manual_seed(seed) once; it sets the classifier's initial weights and the shuffling
  training  torch.optim.Adam, lr 5e-5, batch 12, shuffle, drop_last, 3 epochs (8,748 steps), loss from the model
  test      after training, batch 12 with drop_last: the first 9,996 test reviews
Precision modes and the Fabric setting each one reproduces:
  fp32 (32-true, matmul precision "highest")   fp32-tf32 (32-true, "high")   fp64 (64-true)
  fp16-mixed (16-mixed, with loss scaling)      bf16-mixed (bf16-mixed)
  fp16-naive (16-true)   bf16-naive (bf16-true): the model is cast to 16 bits, so Adam's moments are 16-bit too
Our extension (precision.FlatAdam: float32 moments and update arithmetic, 16-bit weights):
  bf16-true (round to nearest)   bf16-sr (stochastic rounding)   bf16-master (float32 copy)   fp16-true
Also recorded, which the tutorial did not: validation and test accuracy after every epoch, training loss,
the share of weights a step leaves unchanged, and the per-review test outcomes. Finished runs are skipped.
"""
import argparse, contextlib, gc, json, os, platform, time
from pathlib import Path
import numpy as np
import torch
import transformers
from transformers import AutoModelForSequenceClassification
from precision import MODES, Mode, FlatAdam, flatten_parameters

transformers.logging.set_verbosity_error()
ALL = {**MODES, "fp64": Mode(torch.float64), "fp32-tf32": Mode(torch.float32)}
FLAT = {"bf16-true", "bf16-sr", "bf16-master", "fp16-true"}   # ours; every other mode uses torch.optim.Adam
FABRIC = {"fp32": "32-true", "fp32-tf32": "32-true + high", "fp64": "64-true", "fp16-mixed": "16-mixed",
          "bf16-mixed": "bf16-mixed", "fp16-naive": "16-true", "bf16-naive": "bf16-true"}


def load(path, device):
    z = np.load(Path(path) / "tokens.npz")
    return {k: torch.from_numpy(z[k].astype(np.int64)).to(device) for k in z.files}


def batch(data, split, idx):
    x = data[split + "_x"][idx]
    mask = torch.arange(x.shape[1], device=x.device) < data[split + "_len"][idx, None]
    return x, mask.long(), data[split + "_y"][idx]


@torch.no_grad()
def evaluate(model, data, split, n, autocast, bs=64):
    model.eval()
    ctx = torch.autocast("cuda", dtype=autocast) if autocast else contextlib.nullcontext()
    out = []
    for i in range(0, n, bs):
        x, m, y = batch(data, split, torch.arange(i, min(i + bs, n), device=data[split + "_y"].device))
        with ctx:
            out.append(model(input_ids=x, attention_mask=m).logits.float().argmax(-1) == y)
    model.train()
    return torch.cat(out)



def run(data, a, name, seed):
    mode, dev = ALL[name], "cuda"
    torch.backends.cuda.matmul.allow_tf32 = name == "fp32-tf32"   # torch 2.0's default was "highest" (off)
    torch.backends.cudnn.allow_tf32 = name == "fp32-tf32"
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        Path(a.data) / "model", num_labels=2, dtype=torch.float32, attn_implementation="eager",
        use_kernels=False).to(dev, mode.weights)
    named = list(model.named_parameters())
    if name in FLAT:
        flat, grad = flatten_parameters(model)
        opt = FlatAdam(model.parameters(), flat, grad, a.lr, mode.rounding, seed=seed)
        zero = opt.zero_grad
    else:
        opt = torch.optim.Adam(model.parameters(), lr=a.lr)
        zero = opt.zero_grad
    scaler = torch.amp.GradScaler("cuda", enabled=mode.autocast == torch.float16)
    ctx = (lambda: torch.autocast("cuda", dtype=mode.autocast)) if mode.autocast else contextlib.nullcontext

    # weights outside the embeddings (unused embedding rows would look like lost updates), copied to the CPU
    # so the check costs no GPU memory; with a float32 copy, the copy is what carries the update
    offsets = np.cumsum([0] + [p.numel() for _, p in named])
    kept = [(o, p.numel(), p) for o, (n, p) in zip(offsets, named) if "embeddings" not in n]
    def snapshot():
        src = opt.stored if name in FLAT else None
        return torch.cat([(src[o:o + k] if src is not None else p.detach().reshape(-1)).cpu() for o, k, p in kept])

    n_train = min(a.limit, len(data["train_y"])) if a.limit else len(data["train_y"])
    n_val = min(a.limit or 10**9, len(data["val_y"]))
    n_test = min(a.limit or 10**9, len(data["test_y"]))
    loader = torch.utils.data.DataLoader(range(n_train), batch_size=a.batch_size, shuffle=True, drop_last=True)
    res = {"mode": name, "fabric": FABRIC.get(name, "ours"), "seed": seed, "lr": a.lr, "epochs": a.epochs,
           "batch_size": a.batch_size, "n_train": n_train, "train_acc": [], "val_acc": [], "val_acc_tutorial": [],
           "test_acc_epoch": [], "log": [], "unchanged": []}
    step, diverged, window, train_s, peak_alloc, peak_res = 0, False, [], 0.0, 0, 0
    test_epochs = []
    model.train()
    for epoch in range(a.epochs):
        right = torch.zeros((), device=dev, dtype=torch.long); seen = 0
        torch.cuda.synchronize(); t0 = time.perf_counter(); extra = 0.0
        for idx in loader:
            x, m, y = batch(data, "train", idx.to(dev))
            with ctx():
                out = model(input_ids=x, attention_mask=m, labels=y)
            zero()
            scaler.scale(out.loss.float()).backward()
            step += 1
            diag = step % a.diag_every == 0
            if diag:
                torch.cuda.synchronize(); t1 = time.perf_counter(); before = snapshot()
                old_scale = scaler.get_scale() if scaler.is_enabled() else None
                extra += time.perf_counter() - t1
            scaler.step(opt); scaler.update()
            right += (out.logits.argmax(-1) == y).sum(); seen += len(y)
            window.append(out.loss.detach().float())
            if diag:
                torch.cuda.synchronize(); t1 = time.perf_counter()
                skipped = old_scale is not None and scaler.get_scale() < old_scale   # overflow: step skipped on purpose
                res["unchanged"].append({"step": step, "share": None if skipped else (snapshot() == before).float().mean().item()})
                del before
                extra += time.perf_counter() - t1
            if step % a.log_every == 0:
                loss = torch.stack(window).mean().item(); window = []
                res["log"].append({"step": step, "loss": loss})
                if not np.isfinite(loss) and not scaler.is_enabled():
                    diverged = not all(torch.isfinite(p).all() for _, p in named)
                    if diverged:   # NaN weights stay NaN: stopping early gives the same final model
                        break
        torch.cuda.synchronize(); train_s += time.perf_counter() - t0 - extra
        peak_alloc = max(peak_alloc, torch.cuda.max_memory_allocated())
        peak_res = max(peak_res, torch.cuda.max_memory_reserved())
        res["train_acc"].append(right.item() / max(seen, 1))
        val = evaluate(model, data, "val", n_val, mode.autocast)
        test = evaluate(model, data, "test", n_test, mode.autocast)   # ours: the tutorial tested only at the end
        res["val_acc"].append(val.float().mean().item())
        res["val_acc_tutorial"].append(val[:len(val) // a.batch_size * a.batch_size].float().mean().item())
        res["test_acc_epoch"].append(test.float().mean().item())
        test_epochs.append(test.cpu().numpy())
        torch.cuda.reset_peak_memory_stats()
        print(f"  epoch {epoch + 1}: train {res['train_acc'][-1]:.4f} val {res['val_acc'][-1]:.4f} "
              f"test {res['test_acc_epoch'][-1]:.4f}", flush=True)
        if diverged:
            break
    final = test_epochs[-1]
    res.update({
        "status": "diverged" if diverged else "ok", "steps": step,
        "test_acc": float(final.mean()), "test_acc_tutorial": float(final[:len(final) // a.batch_size * a.batch_size].mean()),
        "train_min": train_s / 60, "ms_per_step": 1e3 * train_s / step,
        "peak_alloc_gb": peak_alloc / 1e9, "peak_reserved_gb": peak_res / 1e9,
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "transformers": transformers.__version__,
        "python": platform.python_version(), "data": json.loads((Path(a.data) / "info.json").read_text()),
    })
    del model, opt
    return res, np.array(test_epochs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/tutorial")
    ap.add_argument("--out", default="results/tutorial")
    ap.add_argument("--modes", nargs="+", default=["fp32", "fp16-mixed"], choices=list(ALL))
    ap.add_argument("--seeds", nargs="+", type=int, default=[123])
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--diag-every", type=int, default=500)
    ap.add_argument("--limit", type=int, default=0, help="use only this many reviews per split (smoke tests)")
    a = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("needs a GPU")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    data = load(a.data, "cuda")
    for seed in a.seeds:
        for mode in a.modes:
            name = f"{mode}_s{seed}"
            if (out / f"{name}.json").exists():
                print("skip", name, flush=True); continue
            print(name, flush=True)
            t = time.time()
            res, correct = run(data, a, mode, seed)
            res["wall_s"] = time.time() - t
            np.savez_compressed(out / f"{name}.npz", test_correct=correct)
            tmp = out / f"{name}.tmp"
            tmp.write_text(json.dumps(res, indent=1)); os.replace(tmp, out / f"{name}.json")
            print(f"{name:20s} {res['status']:8s} test {res['test_acc_tutorial']:.4f}  {res['train_min']:5.1f} min "
                  f"{res['ms_per_step']:6.1f} ms/step  peak {res['peak_reserved_gb']:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
