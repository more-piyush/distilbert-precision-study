"""Fine-tune DistilBERT once per (mode, seed, lr, n_train) and write one JSON file per run.

    python train.py --modes fp32 fp16-mixed --seeds 0 1

Finished runs are skipped, so the same command can be repeated after an interruption.
Within a seed, all modes share the initial weights, the training subset and the batch order.
"""
import argparse, contextlib, gc, itertools, json, os, platform, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForSequenceClassification
from precision import MODES, FlatAdam, flatten_parameters

# The float32 baseline must really be float32: no silent TF32 matrix multiplies.
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
transformers.logging.set_verbosity_error()


def load(path, device):
    z = np.load(Path(path) / "tokens.npz")
    return {k: torch.from_numpy(z[k]).to(device) for k in z.files}


def forward(model, x, m, autocast):
    ctx = torch.autocast("cuda", dtype=autocast) if autocast else contextlib.nullcontext()
    with ctx:
        return model(input_ids=x.long(), attention_mask=m.long()).logits.float()


@torch.no_grad()
def predict(model, data, split, n, autocast, bs=128):
    model.eval()
    x, m = data[split + "_x"][:n], data[split + "_m"][:n]
    logits = torch.cat([forward(model, x[i:i + bs], m[i:i + bs], autocast) for i in range(0, len(x), bs)])
    model.train()
    return logits.argmax(-1) == data[split + "_y"][:n], bool(logits.isfinite().all())


def run(data, a, mode_name, seed, lr, n_train):
    mode, dev = MODES[mode_name], "cuda"
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        Path(a.data) / "model", num_labels=2, dtype=torch.float32, use_kernels=False).to(dev, mode.weights)
    # weights outside the embeddings; unused embedding rows would look like "lost" updates
    keep = torch.cat([torch.full((p.numel(),), "embeddings" not in n) for n, p in model.named_parameters()]).to(dev)
    flat, grad = flatten_parameters(model)
    if mode.torch_adam:
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        stored = lambda: flat
        zero = grad.zero_
    else:
        opt = FlatAdam(model.parameters(), flat, grad, lr, mode.rounding, seed=seed)
        stored = lambda: opt.stored
        zero = opt.zero_grad
    scaler = torch.amp.GradScaler("cuda", enabled=mode.autocast == torch.float16)

    rng = np.random.default_rng(seed)
    subset = rng.permutation(len(data["train_y"]))[:n_train]
    if len(subset) < n_train:
        raise SystemExit(f"asked for {n_train} training reviews, only {len(subset)} available")
    steps_per_epoch = n_train // a.batch_size
    log, vals, step, diverged = [], [], 0, False
    window, timed_steps, timed_s, skipped = [], 0, 0.0, 0
    peak = 0   # GPU memory, excluding the diagnostic steps' extra copy of the weights
    whole_window = False   # time only full windows; the first one is warm-up
    model.train(); torch.manual_seed(seed)
    t0 = 0.0
    for epoch in range(a.epochs):
        order = torch.from_numpy(rng.permutation(subset)).to(dev)
        for b in range(steps_per_epoch):
            idx = order[b * a.batch_size:(b + 1) * a.batch_size]
            step += 1
            diag = step % a.log_every == 0
            loss = F.cross_entropy(forward(model, data["train_x"][idx], data["train_m"][idx], mode.autocast), data["train_y"][idx])
            scaler.scale(loss).backward()
            window.append(loss.detach())
            if diag:   # diagnostic steps are not timed
                peak = max(peak, torch.cuda.max_memory_allocated())
                before = stored().clone()
            old_scale = scaler.get_scale() if diag and scaler.is_enabled() else None
            scaler.step(opt); scaler.update(); zero()
            if diag:
                same = ((stored() == before) & keep).sum().item() / keep.sum().item()
                if old_scale is not None and scaler.get_scale() < old_scale:
                    same = None   # overflow: loss scaling skipped this step on purpose
                    skipped += 1
                del before; torch.cuda.reset_peak_memory_stats()
                mean_loss = torch.stack(window).mean().item(); window = []
                log.append({"step": step, "loss": mean_loss, "unchanged": same})
                diverged = not np.isfinite(mean_loss)
                torch.cuda.synchronize(); t0 = time.perf_counter(); whole_window = True
                if diverged:
                    break
            elif whole_window and (step + 1) % a.log_every == 0:
                torch.cuda.synchronize()
                timed_s += time.perf_counter() - t0; timed_steps += a.log_every - 1
        if not diverged:
            peak = max(peak, torch.cuda.max_memory_allocated())
        correct, _ = predict(model, data, "val", None, mode.autocast)
        vals.append(correct.float().mean().item())
        torch.cuda.reset_peak_memory_stats(); whole_window = False   # validation interrupted this window
        if diverged:
            break
    test, finite = predict(model, data, "test", a.n_test, mode.autocast)
    # same weights evaluated in float32: separates the effect on training from the effect on inference
    test32, _ = predict(model.float(), data, "test", a.n_test, None)
    return {
        "mode": mode_name, "seed": seed, "lr": lr, "n_train": n_train, "epochs": a.epochs,
        "batch_size": a.batch_size, "n_test": len(test), "status": "ok" if finite and not diverged else "diverged",
        "test_acc": test.float().mean().item(), "test_acc_eval_fp32": test32.float().mean().item(),
        "val_acc": vals, "ms_per_step": 1e3 * timed_s / timed_steps if timed_steps else None,
        "peak_gb": peak / 1e9, "steps": step, "logged_steps_skipped_by_scaler": skipped, "log": log,
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "transformers": transformers.__version__,
        "python": platform.python_version(), "data": json.loads((Path(a.data) / "info.json").read_text()),
    }, test.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/imdb")
    ap.add_argument("--out", default="results/pilot")
    ap.add_argument("--modes", nargs="+", default=["fp32", "fp16-mixed"], choices=list(MODES))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--lrs", nargs="+", type=float, default=[5e-5])
    ap.add_argument("--n-train", nargs="+", type=int, default=[10000])
    ap.add_argument("--n-test", type=int, default=10000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--log-every", type=int, default=25)
    a = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("needs a GPU")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    data = load(a.data, "cuda")
    for seed, n, lr, mode in itertools.product(a.seeds, a.n_train, a.lrs, a.modes):
        name = f"{mode}_lr{lr:g}_n{n}_s{seed}"
        if (out / f"{name}.json").exists():
            print("skip", name, flush=True); continue
        t = time.time()
        res, correct = run(data, a, mode, seed, lr, n)
        res["wall_s"] = time.time() - t
        np.savez_compressed(out / f"{name}.npz", test_correct=correct)
        tmp = out / f"{name}.tmp"
        tmp.write_text(json.dumps(res, indent=1)); os.replace(tmp, out / f"{name}.json")
        print(f"{name:34s} {res['status']:8s} test {res['test_acc']:.4f} (fp32 eval {res['test_acc_eval_fp32']:.4f})  "
              f"{res['ms_per_step'] or 0:6.1f} ms/step  peak {res['peak_gb']:.2f} GB  {res['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
