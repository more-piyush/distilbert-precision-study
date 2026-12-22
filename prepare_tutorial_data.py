"""Rebuild the tutorial's exact IMDb split and tokenization (Raschka 2023, LLM-finetuning-scripts,
conventional/distilbert-movie-review/mixed-precision-experiment), so GPU jobs need no internet.

    python prepare_tutorial_data.py          # downloads aclImdb_v1.tar.gz (84 MB) from Stanford

What the tutorial's local_dataset_utilities.py does, and how it is reproduced here:
  1. Read aclImdb/{test,train}/{pos,neg}, in that order, files sorted by name.
  2. "Shuffle" with df.reindex(np.random.permutation(df.index)). Every row's index is 0 there
     (rows are concatenated with ignore_index=False), so this returns the rows unchanged.
  3. df.sample(frac=1, random_state=1): train = first 35,000, val = next 5,000, test = last 10,000.
  4. Tokenize each split with padding=True over the whole split and truncation at 512 tokens,
     so every review is padded to the longest one in its split.
No duplicate removal: the tutorial keeps all 50,000 reviews.
"""
import argparse, gc, hashlib, json, shutil, tarfile, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
MD5 = "7c2ac02c03563afcf9b574c7e56c153a"
MODEL = "distilbert/distilbert-base-uncased"


def read_reviews(archive):
    """The 50,000 labelled reviews in the tutorial's order (step 1), read straight from the archive."""
    groups = {(s, l): {} for s in ("test", "train") for l in ("pos", "neg")}
    with tarfile.open(archive, "r:gz") as tar:
        for m in tar:
            parts = m.name.split("/")   # aclImdb/<split>/<label>/<file>.txt
            if m.isfile() and len(parts) == 4 and (parts[1], parts[2]) in groups:
                groups[parts[1], parts[2]][parts[3]] = tar.extractfile(m).read().decode("utf-8")
    rows = [(g[f], int(l == "pos")) for (s, l), g in groups.items() for f in sorted(g)]
    assert len(rows) == 50_000, len(rows)
    return pd.DataFrame(rows, columns=["text", "label"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/tutorial")
    ap.add_argument("--archive", default="data/aclImdb_v1.tar.gz")
    a = ap.parse_args()
    out, archive = Path(a.out), Path(a.archive)
    out.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        print("downloading", URL, flush=True)
        urllib.request.urlretrieve(URL, archive)
    assert hashlib.md5(archive.read_bytes()).hexdigest() == MD5, "unexpected archive"

    df = read_reviews(archive)
    df = df.sample(frac=1, random_state=1).reset_index()   # step 3, as in the tutorial
    parts = {"train": df.iloc[:35_000], "val": df.iloc[35_000:40_000], "test": df.iloc[40_000:]}

    tok, arrays, info = AutoTokenizer.from_pretrained(MODEL), {}, {"source": URL, "max_len": 512}
    for name, d in parts.items():
        x = np.zeros((len(d), 512), np.uint16)   # pad id is 0; the vocabulary fits in 16 bits
        lens = np.zeros(len(d), np.int64)
        for i in range(0, len(d), 1000):   # small batches: cluster Jupyter nodes have under 2 GB of memory
            for j, t in enumerate(tok(d.text.iloc[i:i + 1000].tolist(), truncation=True, max_length=512)["input_ids"]):
                x[i + j, :len(t)], lens[i + j] = t, len(t)
        width = lens.max()   # padding=True over the whole split pads to its longest review
        x = x[:, :width]
        arrays.update({f"{name}_x": x, f"{name}_len": lens.astype(np.int16), f"{name}_y": d.label.to_numpy(np.int64),
                       f"{name}_row": d["index"].to_numpy(np.int32)})   # position in the 50,000-review list
        info[name] = {"n": len(d), "padded_to": int(width), "truncated": int((lens == 512).sum()),
                      "positive": float(d.label.mean()),
                      "md5_texts": hashlib.md5("\n".join(d.text).encode()).hexdigest()}
        print(name, info[name], flush=True)
        del x
    np.savez(out / "tokens.npz", **arrays)
    del df, parts, arrays, tok
    gc.collect()
    (out / "model").mkdir(exist_ok=True)
    for f in ("config.json", "model.safetensors"):   # copy the files; loading the model would cost memory
        shutil.copyfile(hf_hub_download(MODEL, f), out / "model" / f)
    (out / "info.json").write_text(json.dumps(info, indent=1))
    print("saved", out)


if __name__ == "__main__":
    main()
