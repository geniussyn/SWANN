"""Embed a jsonl of texts with the OpenAI embeddings API (text-embedding-3-large, 3072-d).

Each line's "title" and "text" are joined (queries: the text) and truncated to
8,000 tokens (cl100k_base). Output: float32 [n, dim] .npy in input order, as the
API returns it (unit norm). Resumable: shards of 10,000 rows are kept until the end.
Needs the `openai` and `tiktoken` packages and an API key in OPENAI_API_KEY; the
paper's 3 x 10^6 documents are roughly 1.5 x 10^8 tokens.

usage: python prepare/embed_openai.py --texts texts/msmarco/corpus.jsonl --out emb/msmarco_oai_corpus.npy
"""
import argparse
import glob
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

SHARD, BS = 10_000, 512


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--texts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="text-embedding-3-large")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    import tiktoken
    from openai import OpenAI
    client, enc = OpenAI(max_retries=0), tiktoken.get_encoding("cl100k_base")

    def clean(t):
        t = (t or "").strip() or "."
        ids = enc.encode(t, disallowed_special=())
        return enc.decode(ids[:8000]) if len(ids) > 8000 else t

    def call(texts):
        for i in range(10):
            try:
                r = client.embeddings.create(model=a.model, input=texts)
                return np.asarray([d.embedding for d in sorted(r.data, key=lambda d: d.index)], np.float32)
            except Exception as e:                      # rate limits, timeouts
                print("retry", i, type(e).__name__, flush=True)
                time.sleep(min(60, 2 ** i))
        raise RuntimeError("embedding failed")

    texts = []
    with open(a.texts) as f:
        for line in f:
            r = json.loads(line)
            texts.append(clean((r.get("title", "") + " " + r.get("text", "")).strip()))
    sd = a.out + ".shards"
    os.makedirs(sd, exist_ok=True)
    with ThreadPoolExecutor(a.workers) as ex:
        for s in range(0, len(texts), SHARD):
            sp = f"{sd}/{s:09d}.npy"
            if os.path.exists(sp):
                continue
            chunk = texts[s:s + SHARD]
            parts = list(ex.map(lambda i: call(chunk[i:i + BS]), range(0, len(chunk), BS)))
            np.save(sp + ".tmp.npy", np.concatenate(parts)); os.rename(sp + ".tmp.npy", sp)
            print(f"{s + len(chunk)}/{len(texts)}", flush=True)
    dim = np.load(f"{sd}/{0:09d}.npy", mmap_mode="r").shape[1]
    out = np.lib.format.open_memmap(a.out + ".tmp", mode="w+", dtype=np.float32, shape=(len(texts), dim))
    for s in range(0, len(texts), SHARD):
        out[s:s + SHARD] = np.load(f"{sd}/{s:09d}.npy")
    out.flush(); del out
    os.rename(a.out + ".tmp", a.out)
    for f in glob.glob(sd + "/*"):
        os.remove(f)
    os.rmdir(sd)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
