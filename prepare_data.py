"""Tokenize the dataset once and save DistilBERT, so GPU jobs need no internet.

    python prepare_data.py                 # IMDb reviews (downloads ~85 MB)
    python prepare_data.py --synthetic     # made-up reviews, for smoke tests only

Splits are fixed (seed 0) and shared by every run: test comes from IMDb's own test set,
validation is held out of its training set. Exact duplicate reviews are dropped, as are
training reviews that also appear in the test set.
"""
import argparse, gc, json, shutil
from pathlib import Path
import numpy as np
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

MODEL = "distilbert/distilbert-base-uncased"


def imdb():
    from datasets import load_dataset
    tr, te = (load_dataset("stanfordnlp/imdb", split=s).to_pandas().drop_duplicates("text") for s in ("train", "test"))
    tr = tr[~tr.text.isin(set(te.text))]
    return tr, te


def synthetic(n=1500):
    import pandas as pd
    rng = np.random.default_rng(0)
    filler = "the movie was a story about some people in town and then it ended".split()
    words = {0: ["terrible", "boring", "awful"], 1: ["wonderful", "great", "superb"]}

    def make(n):
        y = rng.integers(0, 2, n)
        return pd.DataFrame({"label": y, "text": [
            " ".join(rng.permutation(list(rng.choice(filler, 40)) + list(rng.choice(words[k], 2)))) for k in y]})
    return make(n), make(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/imdb")
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--n-val", type=int, default=2500)
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tr, te = synthetic() if a.synthetic else imdb()
    n_val = min(a.n_val, len(tr) // 5)
    tr, te = tr.sample(frac=1, random_state=0), te.sample(frac=1, random_state=0)
    parts = {"val": tr[:n_val], "train": tr[n_val:], "test": te}
    sizes = {k: len(v) for k, v in parts.items()}
    tok, arrays = AutoTokenizer.from_pretrained(MODEL), {}
    for name, df in parts.items():
        x = np.zeros((len(df), a.max_len), np.int32)
        m = np.zeros((len(df), a.max_len), bool)
        # small batches: tokenizing everything at once needs several GB, and cluster Jupyter nodes have under 2
        for i in range(0, len(df), 500):
            enc = tok(df.text.iloc[i:i + 500].tolist(), truncation=True, padding="max_length",
                      max_length=a.max_len, return_tensors="np")
            x[i:i + 500], m[i:i + 500] = enc["input_ids"], enc["attention_mask"]
            print(f"\rtokenizing {name}: {min(i + 500, len(df))}/{len(df)}", end="", flush=True)
        print()
        arrays.update({f"{name}_x": x, f"{name}_m": m, f"{name}_y": df.label.to_numpy(np.int64)})
    np.savez(out / "tokens.npz", **arrays)
    del tr, te, parts, df, arrays, x, m, enc, tok
    gc.collect()
    print("saving DistilBERT", flush=True)
    (out / "model").mkdir(exist_ok=True)
    for f in ("config.json", "model.safetensors"):   # copy the files; loading the model would cost memory
        shutil.copyfile(hf_hub_download(MODEL, f), out / "model" / f)
    info = {"synthetic": a.synthetic, "max_len": a.max_len, **sizes}
    (out / "info.json").write_text(json.dumps(info, indent=1))
    print("saved", out, info)


if __name__ == "__main__":
    main()
