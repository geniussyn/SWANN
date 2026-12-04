"""BEIR corpus and query texts for the embedding corpora (MS MARCO, NQ, DBPedia-Entity).

Writes <out>/corpus.jsonl and <out>/queries.jsonl ({"_id", "title", "text"} per line);
the row order of corpus.jsonl is the row order of every embedding made from it.

  corpus   a collection larger than 10^6 documents is reduced to 10^6: every
           document judged relevant in the qrels, plus a random sample of the rest
           (seed 42), in collection order. --full also writes corpus_full.jsonl:
           those 10^6 first (same order), then all remaining documents shuffled
           (seed 42), so that every prefix of it extends the 10^6 subset (the
           MS MARCO size study uses the full 8.84M).
  queries  the evaluation split's queries that have qrels (MS MARCO: dev, 6,980;
           NQ: test, 3,452; DBPedia-Entity: test, 400).

Needs the `datasets` package (Hugging Face BeIR/<name> and BeIR/<name>-qrels).

usage: python prepare/beir_texts.py --name msmarco --out texts/msmarco [--full]
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np

SPLIT = {"msmarco": "validation", "nq": "test", "dbpedia-entity": "test"}
NC = 1_000_000


def dump(path, ids, titles, texts):
    with open(path, "w") as f:
        for i, t, x in zip(ids, titles, texts):
            f.write(json.dumps({"_id": str(i), "title": t or "", "text": x or ""}, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", required=True, choices=sorted(SPLIT))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--full", action="store_true", help="also write corpus_full.jsonl")
    a = ap.parse_args()
    from datasets import load_dataset
    a.out.mkdir(parents=True, exist_ok=True)

    q = load_dataset(f"BeIR/{a.name}", "queries", split="queries")
    qtext = {str(r["_id"]): r["text"] for r in q}
    qr = load_dataset(f"BeIR/{a.name}-qrels", split=SPLIT[a.name])
    qids = sorted({str(x) for x in qr["query-id"]} & qtext.keys())
    dump(a.out / "queries.jsonl", qids, [""] * len(qids), [qtext[i] for i in qids])

    c = load_dataset(f"BeIR/{a.name}", "corpus", split="corpus")
    cid = [str(x) for x in c["_id"]]
    if len(cid) > NC:
        rel = {str(x) for x, s in zip(qr["corpus-id"], qr["score"]) if s > 0}
        must = [i for i, x in enumerate(cid) if x in rel]
        ms = set(must)
        rest = [i for i in range(len(cid)) if i not in ms]
        idx = sorted(must + random.Random(42).sample(rest, NC - len(must)))
    else:
        idx = list(range(len(cid)))
    cs = c.select(idx)
    dump(a.out / "corpus.jsonl", cs["_id"], cs["title"], cs["text"])
    print(f"{a.name}: {len(qids)} queries, {len(idx)} documents")
    if a.full:
        chosen = set(idx)
        rest = np.array([i for i in range(len(cid)) if i not in chosen])
        np.random.default_rng(42).shuffle(rest)
        order = idx + rest.tolist()
        full = c.select(order)
        dump(a.out / "corpus_full.jsonl", full["_id"], full["title"], full["text"])
        print(f"  corpus_full.jsonl: {len(order)} documents")


if __name__ == "__main__":
    main()
