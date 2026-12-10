"""holomem — Zero-GPU Semantic Hyperdimensional Memory (VSA/HDC)."""

from .adapters import (
    FastEmbedEmbedding,
    OllamaEmbedding,
    OpenAIEmbedding,
    SentenceTransformerEmbedding,
    cached_embedding,
)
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
from .visualizer import build_visualization_data, export_html_visualizer, render_ascii_hologram

__all__ = [
    "DEFAULT_DIM",
    "DEFAULT_PREFIX_WORDS",
    "Codebook",
    "Conflict",
    "DualChannelEncoder",
    "FastEmbedEmbedding",
    "IdentityEncoder",
    "Memory",
    "NGramTextEncoder",
    "OllamaEmbedding",
    "OpenAIEmbedding",
    "QueryHit",
    "ResonatorNetwork",
    "ResonatorResult",
    "ScalarEncoder",
    "SentenceTransformerEmbedding",
    "SimHashAdapter",
    "WriteResult",
    "binarize",
    "bind",
    "bind_many",
    "bind_packed",
    "build_visualization_data",
    "bundle",
    "cached_embedding",
    "cosine_similarity",
    "export_html_visualizer",
    "hamming_similarity_batch",
    "hamming_topk_cascade",
    "inverse_permute",
    "pack_bipolar",
    "permute",
    "random_bipolar",
    "render_ascii_hologram",
    "unbind",
    "unpack_bipolar",
]

__version__ = "0.2.0"
