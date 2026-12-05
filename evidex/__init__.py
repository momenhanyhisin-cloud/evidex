"""evidex — an auditable claim/evidence retrieval kernel.

W1 scope: tokenisation, inverted index, BM25, per-term audit trail.
Later stages add interpretable features, a numpy logistic reranker and
probability calibration.
"""

from .audit import format_explanation, summarize, trace_query
from .bm25 import BM25, Hit, search
from .index import InvertedIndex, build_index
from .text import char_bigrams, get_tokenizer, normalize, word_tokens

__version__ = "0.1.0"
__all__ = [
    "BM25",
    "Hit",
    "InvertedIndex",
    "build_index",
    "char_bigrams",
    "format_explanation",
    "get_tokenizer",
    "normalize",
    "search",
    "summarize",
    "trace_query",
    "word_tokens",
]
