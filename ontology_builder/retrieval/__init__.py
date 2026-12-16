"""Document Ingestion (PDF / MD / TXT / JSON / Python AST) & Hybrid Retrieval (BM25 + Embedding RRF)."""

from .hybrid import HybridSegmentRetriever, Segment
from .ingest import (
    infer_tool_kind,
    ingest_uploaded_file,
    normalize_json_tool_signatures,
    normalize_stored_signature,
    parse_python_tool_signatures,
    split_sop_segments,
)

__all__ = [
    "HybridSegmentRetriever",
    "Segment",
    "infer_tool_kind",
    "ingest_uploaded_file",
    "normalize_json_tool_signatures",
    "normalize_stored_signature",
    "parse_python_tool_signatures",
    "split_sop_segments",
]
