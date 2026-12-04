"""SWANN: intra-query parallel graph ANN search on GPUs, with Tensor Core distances.

    import swann
    index = swann.Index.build(X, metric="ip", storage="fp16")   # or "fp32", "4bit"
    ids, dist = index.search(Q, k=10)
"""
__version__ = "0.2.0"

from . import engine, refcpu                            # noqa: F401
from .engine import (METRIC_IP, METRIC_L2, POLICY_BEST, POLICY_ROUND_ROBIN,  # noqa: F401
                     SearchState, advance, branch_topk, init_states,
                     merge_branches, search, visited_size,
                     overflow_guard, tensor_cores, code_engine, two_phase)
from .index import Index, SearchConfig                  # noqa: F401
from .build import build_graph                          # noqa: F401
