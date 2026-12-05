"""Timing passes of the small-batch latency study (Table 4), for torch callers (SWANN, Jasper,
IVF-RaBitQ through its C++ API). cagra_tune.py implements the same passes with CuPy for cuVS's
Python binding. One `measure(call, batches, ...)` per setting; every pass is per batch (one query
or one 10-query batch), queries already resident on the device, results left on the device.

  host        host perf_counter around call + device synchronize; per batch the best of R repeats
              after a warm-up ("host_best": the number Table 4 reports); also the first of the R
              repeats ("host_first": the previous query's data is what sits in L2)
  event       CUDA events recorded on the current stream immediately before / after the call
              ("ev_best", "ev_first"): includes GPU idle time while the host is still launching
  prequeued   a spin kernel (longer than the call's host time) is enqueued first, then the start
              event, the call, the end event: every launch is queued while the GPU still spins, so
              the event span is the device execution time without host launch gaps ("busy").
              A call that blocks the host internally exceeds the spin ("blocked" fraction)
  flushed     before each batch a 256 MB device buffer is overwritten (evicts the L2), then ONE
              timed call (host + event): cold-L2 single shot
  profiler    torch.profiler (CUPTI activity tracing) over the first `prof_n` batches: summed
              device time of kernels, memcpy and memset per batch, and their counts
Reported per pass: p50 / p95 / p99 / mean in ms (profiler: per-batch mean in us).
"""
import time
import numpy as np
import torch


def _st(a):
    a = np.asarray(a, dtype=np.float64)
    if a.size == 0:
        return None
    return dict(p50=float(np.median(a)), p95=float(np.percentile(a, 95)), p99=float(np.percentile(a, 99)),
                mean=float(a.mean()), n=int(a.size))


_CYC = None


def cycles_per_ms():
    global _CYC
    if _CYC is None:
        s = torch.cuda.current_stream()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda._sleep(1000); torch.cuda.synchronize()
        e0.record(s); torch.cuda._sleep(20_000_000); e1.record(s); torch.cuda.synchronize()
        _CYC = 20_000_000 / e0.elapsed_time(e1)
    return _CYC


_FLUSH = None


def flush_l2(mb=256):
    global _FLUSH
    if _FLUSH is None:
        _FLUSH = torch.empty(mb * 1024 * 1024 // 4, dtype=torch.float32, device="cuda")
    _FLUSH.fill_(float(np.random.rand()))


def prof_pass(call, batches, pre=None):
    from torch.profiler import profile, ProfilerActivity
    from torch.autograd import DeviceType
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        for Qs in batches:
            if pre:
                pre(Qs)
            call(Qs)
            torch.cuda.synchronize()
    kt = mt = st = 0.0; nk = nm = ns = 0
    for e in p.events():
        if e.device_type != DeviceType.CUDA:
            continue
        dur = e.time_range.elapsed_us()
        nm_ = e.name.lower()
        if nm_.startswith("memcpy"):
            mt += dur; nm += 1
        elif nm_.startswith("memset"):
            st += dur; ns += 1
        else:
            kt += dur; nk += 1
    n = max(1, len(batches))
    return dict(kern_us=kt / n, n_kernels=nk / n, memcpy_us=mt / n, n_memcpy=nm / n, memset_us=st / n,
                n_memset=ns / n, batches=len(batches))


def measure(call, batches, reps=5, prof_n=100, flush_n=None, spin_n=None, pre=None,
            passes=("host", "event", "prequeued", "flushed", "profiler")):
    """call(Qs) issues one search on the current stream (no synchronisation needed). batches: list of device
    query tensors. Returns a dict of pass -> stats."""
    sync = torch.cuda.synchronize
    s = torch.cuda.current_stream()
    pre = pre or (lambda Qs: None)
    for _ in range(3):
        call(batches[0])
    sync()
    out = {}
    if "host" in passes:
        hb, hf = [], []
        for Qs in batches:
            ts = []
            for _ in range(reps):
                pre(Qs); sync(); t0 = time.perf_counter()
                call(Qs); sync()
                ts.append((time.perf_counter() - t0) * 1e3)
            hb.append(min(ts)); hf.append(ts[0])
        out["host_best"] = _st(hb); out["host_first"] = _st(hf)
    if "event" in passes:
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        eb, ef = [], []
        for Qs in batches:
            ts = []
            for _ in range(reps):
                pre(Qs); sync(); e0.record(s); call(Qs); e1.record(s); sync()
                ts.append(e0.elapsed_time(e1))
            eb.append(min(ts)); ef.append(ts[0])
        out["ev_best"] = _st(eb); out["ev_first"] = _st(ef)
    if "prequeued" in passes:
        hp = out.get("host_best", {"p95": 2.0})["p95"]
        spin_ms = max(3.0, 3.0 * hp)
        cyc = int(spin_ms * cycles_per_ms())
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        busy, blk, bb = [], 0, []
        nb = batches[:spin_n] if spin_n else batches
        for Qs in nb:
            ts = []
            for _ in range(max(1, min(reps, 3))):
                pre(Qs); sync(); torch.cuda._sleep(cyc); e0.record(s)
                t0 = time.perf_counter(); call(Qs); tc = (time.perf_counter() - t0) * 1e3
                e1.record(s); sync()
                ts.append(e0.elapsed_time(e1)); blk += tc > 0.8 * spin_ms
            busy.append(min(ts)); bb.append(ts[0])
        out["prequeued_best"] = _st(busy); out["prequeued_first"] = _st(bb)
        out["prequeued_blocked_frac"] = blk / max(1, len(nb) * max(1, min(reps, 3)))
        out["prequeued_spin_ms"] = spin_ms
    if "flushed" in passes:
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        fh, fe = [], []
        for Qs in (batches[:flush_n] if flush_n else batches):
            pre(Qs); flush_l2(); sync()
            t0 = time.perf_counter(); e0.record(s); call(Qs); e1.record(s); sync()
            fh.append((time.perf_counter() - t0) * 1e3); fe.append(e0.elapsed_time(e1))
        out["flushed_host"] = _st(fh); out["flushed_ev"] = _st(fe)
    if "profiler" in passes and prof_n:
        try:
            out["profiler"] = prof_pass(call, batches[:prof_n], pre=pre)
        except Exception as e:                       # noqa: BLE001
            out["profiler"] = dict(error=f"{type(e).__name__}: {str(e)[:200]}")
    return out


def make_batches(Qall, nq, Q, lat_nq):
    """Table-4 query order: batch 1 = queries 0.. (cycled) one at a time; batch Q > 1 = consecutive
    batches of the first lat_nq queries. Returns (device batches, index arrays)."""
    if Q == 1:
        qi = np.resize(np.arange(nq), lat_nq)
    else:
        qi = np.resize(np.arange(nq), max(1, lat_nq // Q) * Q)
    idx = [qi[i:i + Q] for i in range(0, len(qi) - Q + 1, Q)]
    return [Qall[torch.from_numpy(np.asarray(b)).to(Qall.device)].contiguous() for b in idx], idx

