"""Central configuration: paths, model IDs and runtime limits.

Secrets are loaded from ``.env`` only; they are never logged.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

# --- Paths -------------------------------------------------------------------
DATA = ROOT / "data"
RAW = DATA / "raw"
RAW_UNUSED = DATA / "raw_unused"
PROCESSED = DATA / "processed"
CHUNKS = PROCESSED / "chunks.jsonl"
CACHE = DATA / "cache"
GRAPH_DIR = DATA / "graph"
GRAPH_JSON = GRAPH_DIR / "graph.json"
GRAPH_GRAPHML = GRAPH_DIR / "graph.graphml"
VIZ_DIR = GRAPH_DIR / "viz"
EVAL_DIR = ROOT / "eval"

for _d in (PROCESSED, CACHE, GRAPH_DIR, VIZ_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --- Secrets -----------------------------------------------------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()


def require_api_key() -> str:
    """Return the key or stop with a one-line message."""
    if not GROQ_API_KEY:
        raise SystemExit("GROQ_API_KEY is missing. Copy .env.example to .env and set it.")
    return GROQ_API_KEY

GROQ_BASE_URL = "https://api.groq.com/openai/v1"   # REST endpoints
GROQ_SDK_BASE_URL = "https://api.groq.com"          # the SDK appends /openai/v1 itself

# --- Models ------------------------------------------------------------------
# Requested defaults were llama-3.3-70b-versatile / openai-gpt-oss-120b, but the
# account used here only exposes gpt-oss-120b, gpt-oss-20b and qwen3.8-27b.
# Substitution is validated at startup in llm.verify_models().
EXTRACT_MODEL = os.getenv("EXTRACT_MODEL", "openai/gpt-oss-20b")
ANSWER_MODEL = os.getenv("ANSWER_MODEL", "openai/gpt-oss-120b")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "qwen/qwen3.8-27b")

if JUDGE_MODEL == ANSWER_MODEL:  # judge must be independent of the answerer
    JUDGE_MODEL = "qwen/qwen3.8-27b"

EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")

# --- LLM runtime limits ------------------------------------------------------
MAX_REQUESTS_PER_MIN = 25
TOKENS_PER_MIN = 6000          # conservative free-tier guard per model
MAX_RETRIES = 5
RETRY_BACKOFF = (1, 2, 4, 8, 16)

# --- Retrieval / chunking ----------------------------------------------------
CHUNK_MAX_TOKENS = 400
CHUNK_OVERLAP_TOKENS = 60
CONTEXT_MAX_TOKENS = 2400
VECTOR_TOP_K = 6
ENTITY_LINK_MIN_SIM = 0.80
MERGE_SIM = 0.92
