# Contributing to SWANN

Bug reports, documentation fixes, examples and code changes are welcome.

## Setup

You need the GPU, CUDA toolkit, Python and PyTorch versions listed in the [README](../README.md#install).

```bash
git clone https://github.com/geniussyn/SWANN.git
cd SWANN
pip install -e ".[test]"
```

The CUDA sources are compiled on first use and again after a change to them.

## Where things are

The [architecture](../docs/architecture.md) maps each step of construction and search to its source file.

## Before opening a pull request

1. Run `pytest tests`. The tests compare the kernels with CPU references and brute force. They need a GPU and
   are skipped without one, so a run without a GPU does not check the kernels.
2. Add a test for a bug fix or a new code path.
3. Update the [API reference](../docs/api.md) if a call or a setting changes.
4. For a performance change, give the GPU, dataset, batch size, settings and recall with the throughput before
   and after.

Keep each pull request to one change and open it against `main`.
