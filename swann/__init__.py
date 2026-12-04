"""SWANN: intra-query parallelism for GPU graph ANN search with tensor cores.

    import swann
    index = swann.Index.build(X, metric="ip")     # graph (degree 64) + 4-bit codes
    ids, dist = index.search(Q, k=10, branches=8, queue=16, stop_eps=0.05)

Modules: `build` (the graph builder), `engine` (the search kernel and its state),
`seeds` (seed selection from the pool), `index` (the two calls above), `refcpu`
(a CPU reference of the search, for tests).
"""
__version__ = "1.0.0"

from . import engine, seeds                                  # noqa: F401
from .engine import METRIC_IP, METRIC_L2, search, set_scoring  # noqa: F401
from .build import build_graph                               # noqa: F401
from .index import Index, SearchConfig                       # noqa: F401

__all__ = ["Index", "SearchConfig", "build_graph", "search", "set_scoring", "engine", "seeds",
           "METRIC_IP", "METRIC_L2"]
