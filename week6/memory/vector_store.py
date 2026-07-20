"""
memory/vector_store.py
-----------------------
PART 1 — FAISS Long-Term Memory

Every report the Report Agent generates gets embedded using
OpenAI's text-embedding-3-small model and stored in a local
FAISS vector index saved to disk at vector_store/faiss_index.

When a new query arrives, the Research Agent searches this index
for similar past reports and injects the top matches as context —
this is Retrieval-Augmented Generation (RAG).

How it works:
  1. Report is written for TCS.NS
  2. Report text is embedded → 1536-dim vector
  3. Vector + metadata saved to FAISS index on disk
  4. Next time TCS is asked about:
     - Query "TCS analysis" is embedded
     - FAISS finds the 3 most similar past reports
     - Those reports are injected into the Research Agent context
     - Report Agent produces a richer, more informed answer

Cost: text-embedding-3-small costs $0.02 per million tokens
      (~1000-word report = ~750 tokens = $0.000015 per report)
      Essentially free.
"""

import os
import sys
import json
import pickle
import numpy as np
from datetime import datetime
from openai   import OpenAI
from dotenv   import load_dotenv

load_dotenv()
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    print("[VectorStore] WARNING: faiss-cpu not installed. Run: pip install faiss-cpu")

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Paths for persisting the index and metadata to disk
BASE_DIR        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VECTOR_DIR      = os.path.join(BASE_DIR, "vector_store")
INDEX_PATH      = os.path.join(VECTOR_DIR, "faiss_index.bin")
METADATA_PATH   = os.path.join(VECTOR_DIR, "metadata.json")
EMBEDDING_DIM   = 1536    # dimension of text-embedding-3-small output


def _get_embedding(text: str) -> np.ndarray:
    """
    Calls OpenAI embeddings API to convert text into a 1536-dim vector.
    Cost: $0.02 per million tokens (~free for project use)
    """
    response = client.embeddings.create(
        model = "text-embedding-3-small",
        input = text[:8000],  # truncate very long reports
    )
    vector = np.array(response.data[0].embedding, dtype=np.float32)
    return vector


def _load_index():
    """
    Loads the FAISS index and metadata from disk.
    If no index exists yet, creates a fresh empty one.
    """
    os.makedirs(VECTOR_DIR, exist_ok=True)

    if os.path.exists(INDEX_PATH) and os.path.exists(METADATA_PATH):
        index = faiss.read_index(INDEX_PATH)
        with open(METADATA_PATH, "r") as f:
            metadata = json.load(f)
        return index, metadata
    else:
        # L2 (Euclidean) flat index — exact search, fine for small collections
        index    = faiss.IndexFlatL2(EMBEDDING_DIM)
        metadata = []   # list of dicts: [{symbol, date, report_preview}, ...]
        return index, metadata


def _save_index(index, metadata: list):
    """Persists the FAISS index and metadata to disk."""
    os.makedirs(VECTOR_DIR, exist_ok=True)
    faiss.write_index(index, INDEX_PATH)
    with open(METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2)


def store_report(symbol: str, report_text: str) -> bool:
    """
    Embeds a report and adds it to the FAISS index.
    Called by the Report Agent after every report is generated.

    Returns True if stored successfully, False if FAISS not available.
    """
    if not FAISS_AVAILABLE:
        return False

    try:
        # Create a searchable text combining symbol + report
        text_to_embed = f"Stock: {symbol}\n\n{report_text}"
        vector        = _get_embedding(text_to_embed)

        index, metadata = _load_index()

        # Add vector to FAISS index
        index.add(vector.reshape(1, -1))

        # Store metadata so we can return readable results
        metadata.append({
            "symbol"        : symbol,
            "stored_at"     : datetime.utcnow().isoformat(),
            "report_preview": report_text[:300],    # first 300 chars for display
            "report_full"   : report_text[:2000],   # full report for context injection
        })

        _save_index(index, metadata)
        print(f"[VectorStore] Report for {symbol} stored. "
              f"Total reports in index: {index.ntotal}")
        return True

    except Exception as e:
        print(f"[VectorStore] ERROR storing report for {symbol}: {e}")
        return False


def search_similar_reports(query: str, symbol: str = None,
                            top_k: int = 3) -> list:
    """
    Searches the FAISS index for reports similar to the query.

    query  : natural language query (e.g. "TCS risk analysis")
    symbol : if provided, filters results to this symbol only
    top_k  : how many results to return

    Returns a list of dicts with symbol, stored_at, report_full.
    Returns empty list if index is empty or FAISS not available.
    """
    if not FAISS_AVAILABLE:
        return []

    try:
        index, metadata = _load_index()

        if index.ntotal == 0:
            return []   # no reports stored yet

        query_vector = _get_embedding(query)
        distances, indices = index.search(query_vector.reshape(1, -1), top_k * 2)

        results = []
        for idx in indices[0]:
            if idx == -1 or idx >= len(metadata):
                continue
            entry = metadata[idx]

            # Optional: filter by symbol
            if symbol and entry["symbol"] != symbol:
                continue

            results.append(entry)
            if len(results) >= top_k:
                break

        return results

    except Exception as e:
        print(f"[VectorStore] ERROR searching: {e}")
        return []


def get_index_stats() -> dict:
    """Returns stats about what's currently in the vector store."""
    if not FAISS_AVAILABLE:
        return {"error": "faiss-cpu not installed"}

    try:
        index, metadata = _load_index()
        symbols = list({m["symbol"] for m in metadata})
        return {
            "total_reports": index.ntotal,
            "symbols_covered": symbols,
            "index_path": INDEX_PATH,
        }
    except Exception as e:
        return {"error": str(e)}


if __name__ == "__main__":
    print("=== Vector Store Stats ===")
    stats = get_index_stats()
    print(f"Total reports stored: {stats.get('total_reports', 0)}")
    print(f"Symbols covered     : {stats.get('symbols_covered', [])}")
