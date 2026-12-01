"""EQ-Mem: risk-controlled memory reading for streaming video-LLMs.

A frozen video-LLM is read through two experts, a perception expert on the last frames at high resolution and a memory
expert that also reads a few low-resolution groups of the past in a separate vision block, and it looks back only when
the perception pass is unsure, with a conformal bound on the harm of looking back. No parameter is trained.

    eqmem.reader      ReaderConfig, GroupStore, EQReader           the method
    eqmem.conformal   crc_threshold, confidence_features           the deferral threshold and score
    eqmem.stream      ClipTokens, compose                          contexts built from whole temporal groups
    eqmem.clips       QuestionClips, PROTOCOLS                     encodings of a question's clip, clip cache
    eqmem.methods     run_eqmem, run_recent, run_fluxmem, run_full the readers the driver runs
    eqmem.trace       Tracer                                       per-question attention / hidden-state / logit traces
    eqmem.bench       OVO-Bench, StreamingBench, Video-MME, MLVU, LongVideoBench
    eqmem.report      tables, cross-fitted deferral, paired video-cluster statistics
    eqmem.baselines   FluxMem-fair
    eqmem.hf          the stock model: handles, prefill, greedy decoding
"""

from .conformal import crc_threshold
from .reader import EQReader, GroupStore, ReaderConfig, fill_store

__version__ = "0.5.0"
__all__ = ["EQReader", "GroupStore", "ReaderConfig", "fill_store", "crc_threshold", "__version__"]
