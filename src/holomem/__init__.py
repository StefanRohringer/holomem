"""holomem — Zero-GPU Semantic Hyperdimensional Memory (VSA/HDC)."""

from .algebra import (
    DEFAULT_DIM,
    DEFAULT_PREFIX_WORDS,
    binarize,
    bind,
    bind_many,
    bind_packed,
    bundle,
    cosine_similarity,
    hamming_similarity_batch,
    hamming_topk_cascade,
    inverse_permute,
    pack_bipolar,
    permute,
    random_bipolar,
    unbind,
    unpack_bipolar,
)
from .codebook import Codebook
from .encoders import (
    DualChannelEncoder,
    IdentityEncoder,
    NGramTextEncoder,
    ScalarEncoder,
    SimHashAdapter,
)
from .memory import Conflict, Memory, QueryHit, WriteResult
from .resonator import ResonatorNetwork, ResonatorResult

__all__ = [
    "DEFAULT_DIM",
    "DEFAULT_PREFIX_WORDS",
    "Codebook",
    "Conflict",
    "DualChannelEncoder",
    "IdentityEncoder",
    "Memory",
    "NGramTextEncoder",
    "QueryHit",
    "ResonatorNetwork",
    "ResonatorResult",
    "ScalarEncoder",
    "SimHashAdapter",
    "WriteResult",
    "binarize",
    "bind",
    "bind_many",
    "bind_packed",
    "bundle",
    "cosine_similarity",
    "hamming_similarity_batch",
    "hamming_topk_cascade",
    "inverse_permute",
    "pack_bipolar",
    "permute",
    "random_bipolar",
    "unbind",
    "unpack_bipolar",
]

__version__ = "0.1.0"
