"""
FinSight — RAG Pipeline
Ingests SEC filings from EDGAR → chunks → embeds → stores in ChromaDB
Retrieval uses cosine similarity with SentenceTransformer embeddings
No API keys required.
"""

import re
import os
import requests
import chromadb
from chromadb.utils import embedding_functions

# ── Config ───────────────────────────────────────────────────────────────────

CHROMA_PATH   = "./chroma_db"
COLLECTION    = "sec_filings"
CHUNK_SIZE    = 512       # words
CHUNK_OVERLAP = 64        # words
TOP_K         = 5
EMBED_MODEL   = "all-MiniLM-L6-v2"

HEADERS = {"User-Agent": "FinSight palakkesarvani@example.com"}


# ── ChromaDB Client ───────────────────────────────────────────────────────────

def get_chroma_collection():
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)
    collection = client.get_or_create_collection(
        name=COLLECTION,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"}
    )
    return collection


# ── SEC EDGAR Helpers ─────────────────────────────────────────────────────────

def get_cik(ticker: str) -> str | None:
    """Look up CIK number for a ticker via EDGAR."""
    try:
        r = requests.get(
            "https://efts.sec.gov/LATEST/search-index?q=%22"
            + ticker.upper()
            + "%22&forms=10-K",
            headers=HEADERS, timeout=10
        )
        hits = r.json().get("hits", {}).get("hits", [])
        if hits:
            return hits[0]["_source"].get("entity_id")
    except Exception:
        pass

    # Fallback: company tickers JSON
    try:
        r = requests.get(
            "https://www.sec.gov/files/company_tickers.json",
            headers=HEADERS, timeout=10
        )
        data = r.json()
        for entry in data.values():
            if entry.get("ticker", "").upper() == ticker.upper():
                return str(entry["cik_str"]).zfill(10)
    except Exception:
        pass

    return None


def get_filing_urls(cik: str, filing_type: str, limit: int) -> list[dict]:
    """Get recent filing URLs from EDGAR submissions API."""
    try:
        cik_padded = cik.zfill(10)
        r = requests.get(
            f"https://data.sec.gov/submissions/CIK{cik_padded}.json",
            headers=HEADERS, timeout=15
        )
        data = r.json()
        filings = data.get("filings", {}).get("recent", {})

        forms      = filings.get("form", [])
        dates      = filings.get("filingDate", [])
        accessions = filings.get("accessionNumber", [])

        results = []
        for form, date, acc in zip(forms, dates, accessions):
            if form == filing_type and len(results) < limit:
                acc_clean = acc.replace("-", "")
                url = (
                    f"https://www.sec.gov/Archives/edgar/data/"
                    f"{int(cik)}/{acc_clean}/{acc}.txt"
                )
                results.append({"date": date, "accession": acc, "url": url})

        return results
    except Exception:
        return []


def fetch_filing_text(url: str, max_chars: int = 50_000) -> str:
    """Download and clean filing text from SEC EDGAR."""
    try:
        r = requests.get(url, headers=HEADERS, timeout=30)
        text = r.text[:max_chars]

        # Remove HTML tags and clean up
        text = re.sub(r'<[^>]+>', ' ', text)
        text = re.sub(r'&[a-zA-Z]+;', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'[^\x00-\x7F]', '', text)

        return text.strip()
    except Exception:
        return ""


# ── Chunking ──────────────────────────────────────────────────────────────────

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping word-level chunks."""
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        if len(chunk.strip()) > 50:   # skip tiny chunks
            chunks.append(chunk)
        start += chunk_size - overlap

    return chunks


# ── Ingestion ─────────────────────────────────────────────────────────────────

def ingest_ticker(ticker: str, filing_type: str = "10-K", limit: int = 2) -> dict:
    """
    Full ingestion pipeline:
    1. Look up CIK
    2. Get filing URLs
    3. Fetch + clean text
    4. Chunk
    5. Store in ChromaDB
    """
    collection = get_chroma_collection()

    cik = get_cik(ticker)
    if not cik:
        return {"success": False, "message": f"Could not find CIK for ticker '{ticker}'"}

    filing_urls = get_filing_urls(cik, filing_type, limit)
    if not filing_urls:
        return {"success": False, "message": f"No {filing_type} filings found for {ticker}"}

    total_chunks = 0
    ingested_filings = []

    for filing in filing_urls:
        text = fetch_filing_text(filing["url"])
        if not text:
            continue

        chunks = chunk_text(text)
        if not chunks:
            continue

        ids       = [f"{ticker}_{filing['accession']}_{i}" for i in range(len(chunks))]
        metadatas = [
            {
                "ticker":       ticker.upper(),
                "filing_type":  filing_type,
                "filing_date":  filing["date"],
                "accession":    filing["accession"],
                "chunk_index":  i,
            }
            for i in range(len(chunks))
        ]

        # Upsert in batches of 100
        batch = 100
        for start in range(0, len(chunks), batch):
            collection.upsert(
                ids=ids[start:start+batch],
                documents=chunks[start:start+batch],
                metadatas=metadatas[start:start+batch],
            )

        total_chunks += len(chunks)
        ingested_filings.append({"accession": filing["accession"], "date": filing["date"], "chunks": len(chunks)})

    if total_chunks == 0:
        return {"success": False, "message": "Filing text could not be extracted"}

    return {
        "success": True,
        "ticker": ticker.upper(),
        "filing_type": filing_type,
        "filings": ingested_filings,
        "total_chunks_added": total_chunks,
    }


# ── Retrieval ─────────────────────────────────────────────────────────────────

def retrieve(query: str, ticker: str | None = None, top_k: int = TOP_K) -> list[str]:
    """
    Retrieve top-K relevant chunks from ChromaDB for a query.
    Optionally filter by ticker.
    """
    collection = get_chroma_collection()

    where = {"ticker": ticker.upper()} if ticker else None

    try:
        results = collection.query(
            query_texts=[query],
            n_results=top_k,
            where=where,
        )
        return results["documents"][0] if results["documents"] else []
    except Exception:
        return []


# ── Stats ─────────────────────────────────────────────────────────────────────

def get_collection_stats() -> dict:
    """Return stats about the current ChromaDB collection."""
    try:
        collection = get_chroma_collection()
        count = collection.count()

        # Get distinct tickers
        if count > 0:
            sample = collection.get(limit=min(count, 500), include=["metadatas"])
            tickers = list({m.get("ticker", "") for m in sample["metadatas"] if m.get("ticker")})
        else:
            tickers = []

        return {"total_chunks": count, "tickers_ingested": tickers}
    except Exception as e:
        return {"total_chunks": 0, "tickers_ingested": [], "error": str(e)}
