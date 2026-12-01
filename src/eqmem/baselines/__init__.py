"""Baselines that act between the vision tower and the language model.

`FluxMemPolicy` is our function-by-function port of the released FluxMem (Xie et al., CVPR 2026) onto the stock
`transformers` model; run without a query-anchored window it is the "FluxMem-fair" row of the paper.
"""

from .base import MemoryPolicy, Selection, keep_all
from .fluxmem import FluxMemPolicy

__all__ = ["MemoryPolicy", "Selection", "keep_all", "FluxMemPolicy"]
