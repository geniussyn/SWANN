"""Embed a jsonl of texts with Qwen3-Embedding-8B (4096-d) through vLLM.

Passages are embedded as "title text"; queries take the model's retrieval
instruction (--instruct), "Instruct: <task>\nQuery:<text>". Last-token pooling,
bf16, 512-token truncation, L2-normalised float32 output in input order.
Resumable: shards of 200,000 rows are kept until the end. Needs vllm and a GPU.

Instructions used in the paper:
  msmarco         "Given a web search query, retrieve relevant passages that answer the query"
  nq              "Given a question, retrieve Wikipedia passages that answer the question"
  dbpedia-entity  "Given a query, retrieve relevant entity descriptions from DBPedia"

usage: python prepare/embed_qwen.py --texts texts/msmarco/corpus.jsonl --out emb/msmarco_qwen_corpus.npy
       python prepare/embed_qwen.py --texts texts/msmarco/queries.jsonl --out emb/msmarco_qwen_queries.npy \\
              --instruct "Given a web search query, retrieve relevant passages that answer the query"
"""
import argparse
import glob
import json
import os
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--texts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--instruct", default=None, help="query instruction; omit for passages")
    ap.add_argument("--model", default="Qwen/Qwen3-Embedding-8B")
    ap.add_argument("--maxlen", type=int, default=512)
    ap.add_argument("--shard", type=int, default=200_000)
    a = ap.parse_args()

    texts = []
    with open(a.texts) as f:
        for line in f:
            r = json.loads(line)
            t = (r.get("title", "") + " " + r.get("text", "")).strip() or "."
            texts.append(f"Instruct: {a.instruct}\nQuery:{t}" if a.instruct else t)
    n = len(texts)
    from vllm import LLM
    llm = LLM(model=a.model, runner="pooling", dtype="bfloat16", max_model_len=a.maxlen,
              gpu_memory_utilization=0.92, enable_prefix_caching=False)
    sd = a.out + ".shards"
    os.makedirs(sd, exist_ok=True)
    t0 = time.time()
    for s in range(0, n, a.shard):
        sp = f"{sd}/{s:09d}.npy"
        if os.path.exists(sp):
            continue
        outs = llm.embed(texts[s:s + a.shard], use_tqdm=False,
                         tokenization_kwargs={"truncation": True, "max_length": a.maxlen})
        E = np.asarray([o.outputs.embedding for o in outs], np.float32)
        E /= np.linalg.norm(E, axis=1, keepdims=True).clip(1e-12)
        np.save(sp + ".tmp.npy", E); os.rename(sp + ".tmp.npy", sp)
        print(f"{min(s + a.shard, n)}/{n}  {time.time() - t0:.0f} s", flush=True)
    dim = np.load(f"{sd}/{0:09d}.npy", mmap_mode="r").shape[1]
    out = np.lib.format.open_memmap(a.out + ".tmp", mode="w+", dtype=np.float32, shape=(n, dim))
    for s in range(0, n, a.shard):
        out[s:s + a.shard] = np.load(f"{sd}/{s:09d}.npy")
    out.flush(); del out
    os.rename(a.out + ".tmp", a.out)
    for f in glob.glob(sd + "/*"):
        os.remove(f)
    os.rmdir(sd)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
