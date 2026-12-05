"""The selection protocol of Table 4, shared by every method (swann_tune.py, cagra_tune.py,
fixed.py): each method is tuned and timed in the same way, per batch size Q and recall target T.

  1 candidates   settings whose whole-set recall (`recall_full`, from the method's grid run) >= T
  2 probe        host pass, best of 2 per batch, on 64 queries (Q = 1) / 8 batches (Q > 1);
                 candidates ranked by p50
  3 finalists    the `finalists` fastest probes (SWANN: plus its fastest V = 1 setting) timed with
                 the host pass (best of `reps`) over the timed query set (`lat_nq` queries: queries
                 0.. one at a time, or consecutive Q-query batches), with recall@10 (tie-aware) of
                 the timed queries (`recall_timed`)
  4 winner       the lowest host p50 among finalists with recall_timed >= T (if none: the next
                 `finalists` probes)
  5 report       the winner measured again with every timing pass (host, event, prequeued,
                 flushed, profiler); Table 4 reports this fresh host_best p50

Settings are grouped by `mode` (SWANN: claim mode; CAGRA: binding usage), and steps 3-5 run per
mode, so the output holds one winner per (Q, T, mode). summary.py picks the fastest mode.
"""
import time


def tune(cands, key, call_for, ids_for, make_batches, measure, recall_of, *, batches, targets,
         probe_nq=64, lat_nq=500, reps=5, finalists=6, prof_n=100, flush_n=None, release=lambda: None,
         v1_reference=False, label="", log=print, dump=lambda: None, out=None):
    """cands: setting dicts with 'recall_full' and 'mode'. key(s) -> hashable. call_for(s, Q) ->
    call(Qs) issuing one search. ids_for(result) -> numpy ids. make_batches(Q, n) -> (device
    batches, index arrays). measure(call, batches, reps=, passes=, prof_n=, flush_n=) -> dict.
    recall_of(ids_list, idx_list) -> tie-aware recall. Fills out["probes"], out["finalists"],
    out["rows"]."""
    out = out if out is not None else {}
    probes, finals, rows = (out.setdefault(k, []) for k in ("probes", "finalists", "rows"))
    for Q in batches:
        pb, _ = make_batches(Q, probe_nq if Q == 1 else 8 * Q)
        fb, fidx = make_batches(Q, lat_nq)
        pool = [s for s in cands if s["recall_full"] >= min(targets)]
        seen, pr = set(), {}
        t0 = time.time()
        for s in pool:
            k = key(s)
            if k in seen:
                continue
            seen.add(k)
            try:
                m = measure(call_for(s, Q), pb, reps=2, passes=("host",))
                pr[k] = m["host_best"]["p50"]
                probes.append(dict(batch=Q, **s, probe_p50=pr[k]))
            except Exception as e:                       # a setting the library or GPU refuses
                log(f"probe refused Q={Q} {s} {type(e).__name__}: {str(e)[:80]}")
            release()
        log(f"{label} Q={Q} probed {len(pr)} settings in {time.time() - t0:.0f}s")
        dump()
        fin = {}

        def final_host(s):
            k = key(s)
            if k not in fin:
                call = call_for(s, Q)
                ids = [ids_for(call(Qs)) for Qs in fb]
                rc = recall_of(ids, fidx)
                m = measure(call, fb, reps=reps, passes=("host",))
                fin[k] = dict(batch=Q, **s, recall_timed=rc, host_best=m["host_best"], host_first=m["host_first"])
                finals.append(fin[k])
                release()
                log(f"  final Q={Q} {s} recall_timed={rc:.4f} host_best={m['host_best']['p50']:.4f}")
            return fin[k]

        full = {}
        for T in targets:
            modes = sorted({s["mode"] for s in pool if s["mode"] != "V1"}) or ["V1"]
            for mode in modes:
                q = [s for s in pool if s["recall_full"] >= T and s["mode"] in (mode, "V1") and key(s) in pr]
                q.sort(key=lambda s: pr[key(s)])
                win = None
                for st in range(0, len(q), finalists):
                    grp = q[st:st + finalists]
                    if st == 0 and v1_reference:
                        grp = grp + [s for s in [s for s in q if s["mode"] == "V1"][:1] if s not in grp]
                    ok = [f for f in (final_host(s) for s in grp) if f["recall_timed"] >= T]
                    if ok:
                        win = min(ok, key=lambda f: f["host_best"]["p50"])
                        break
                if win is None:
                    rows.append(dict(batch=Q, target=T, mode=mode, mode_slot=mode, role="winner",
                                     error="no setting reaches target"))
                    log(f"{label} Q={Q} T={T} {mode}: unreachable")
                    continue
                roles = [("winner", win)]
                if v1_reference and mode == modes[0]:   # fastest V = 1 finalist meeting T (reference)
                    v1f = [f for f in fin.values() if f["mode"] == "V1" and f["recall_timed"] >= T
                           and f["recall_full"] >= T]
                    if v1f:
                        roles.append(("V1ref", min(v1f, key=lambda f: f["host_best"]["p50"])))
                for role, f in roles:
                    s = {k_: f[k_] for k_ in f if k_ not in ("batch", "recall_timed", "host_best", "host_first")}
                    k = key(s)
                    if k not in full:
                        full[k] = measure(call_for(s, Q), fb, reps=reps, prof_n=prof_n, flush_n=flush_n)
                        release()
                    rows.append(dict(batch=Q, target=T, mode_slot=mode, role=role, **s,
                                     recall_timed=f["recall_timed"], select_host_best=f["host_best"],
                                     probe_p50=pr[k], **full[k]))
                    log(f"{label} {role} Q={Q} T={T} {s} recall_timed={f['recall_timed']:.4f} "
                        f"host_best_p50={full[k]['host_best']['p50']:.4f}")
                dump()
    return out
