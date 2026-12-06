"""Small helpers of the Table 4 scripts: recall of the timed queries, partial / final output."""
import json
import sys
from pathlib import Path

import numpy as np

BENCH = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BENCH))
sys.path.append(str(BENCH / "baselines"))   # last: baselines/jasper.py must not shadow the jasper package


def recall_timed(Qc, Xc, kth, ip, ids_list, idx_list, k=10):
    """Tie-aware recall@k (bench/common.py's definition) of the timed queries."""
    from common import exact_scores_fp64
    got = np.concatenate([np.asarray(i) for i in ids_list]).astype(np.int64)[:, :k]
    got = np.where((got < 0) | (got >= Xc.shape[0]), -1, got)
    qi = np.concatenate(idx_list)
    f = exact_scores_fp64(Qc[qi], Xc, got, ip)
    kq = kth[qi]
    return float((f >= (kq - (1e-9 + 1e-7 * np.abs(kq)))[:, None]).sum() / (len(qi) * k))


class Output:
    """Writes <out>.partial while running and <out> at the end (an existing <out> means done)."""

    def __init__(self, path, **info):
        self.path, self.info, self.data = Path(path), info, {}

    def dump(self, final=False):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tgt = self.path if final else self.path.with_suffix(".partial")
        payload = dict(self.info, **self.data)
        if final:
            try:
                from common import environment
                payload.setdefault("env", environment())
            except Exception:                            # cuVS env without torch
                pass
        tgt.write_text(json.dumps(payload, indent=1))
        if final:
            self.path.with_suffix(".partial").unlink(missing_ok=True)
            print("wrote", self.path, flush=True)


def mode_label(claim, bound=True):
    """The mode name of a coordination variant: the claim mode, "|tauoff" without the bound."""
    return claim if bound else f"{claim}|tauoff"


def variant(mode):
    """(claim, bound) of a mode name (inverse of mode_label; "V1" -> evaluation, bound on)."""
    if mode == "V1":
        return "evaluation", True
    claim, _, tau = mode.partition("|")
    return claim, tau != "tauoff"


def load_grid(paths, modes):
    """Candidate settings of SWANN from whole-set recall tables: bench/swann_lowbatch.py outputs
    (one per claim mode: {"claim": ..., "table": [...]}) or a combined {"tables": {mode: [...]}}
    (mode names "swann" = evaluation, "claimexp" = expansion are accepted). V = 1 rows are one
    branch per query, identical in both modes, and become mode "V1". A run with the shared bound
    off (swann_lowbatch.py --no-bound) is mode "<claim>|tauoff" (see `variant`)."""
    alias = {"swann": "evaluation", "claimexp": "expansion"}
    cands, seen = [], set()
    for p in paths:
        j = json.loads(Path(p).read_text())
        tables = j["tables"] if "tables" in j else {
            mode_label(j.get("claim", "evaluation"), j.get("bound", True)): j["table"]}
        for tm, tab in tables.items():
            tm = alias.get(tm, tm)
            if tm not in modes:
                continue
            for t in tab:
                mode = "V1" if t["V"] == 1 else tm
                s = dict(mode=mode, V=t["V"], L=t["L"], eps=t["eps"], B=t["B"], depth=t.get("depth", 32),
                         recall_full=t.get("recall_tie", t.get("recall")))
                k = (s["mode"], s["V"], s["L"], s["eps"], s["B"], s["depth"])
                if k not in seen:
                    seen.add(k)
                    cands.append(s)
    return cands
