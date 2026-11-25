"""RAG Service — Phase 3.

Provides document ingestion, chunking, embedding, and vector retrieval using:
  - ChromaDB (local persistent vector store at ./chroma_db)
  - all-MiniLM-L6-v2 (reuses the Phase 2 singleton from query_analyzer)
  - langchain-text-splitters RecursiveCharacterTextSplitter for chunking
  - pypdf for PDF text extraction

Public API:
  - RAGService.ingest_document(filename, content_bytes, mime_type) -> int  (returns chunk count)
  - RAGService.retrieve(prompt, top_k=3, threshold=0.35) -> List[RAGChunk]
  - RAGService.list_documents() -> List[dict]
  - RAGService.delete_document(doc_id) -> bool
"""

import os
import uuid
import logging
import asyncio
from typing import List, Optional
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CHROMA_DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "chroma_db")
COLLECTION_NAME = "knowledge_base"
DEFAULT_CHUNK_SIZE = 512
DEFAULT_CHUNK_OVERLAP = 64

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class RAGChunk:
    """A retrieved document chunk with similarity score and metadata."""
    chunk_id: str
    doc_id: str
    filename: str
    text: str
    similarity: float
    chunk_index: int


# ---------------------------------------------------------------------------
# Lazy singletons
# ---------------------------------------------------------------------------
_chroma_client = None
_collection = None
_chroma_lock = asyncio.Lock()


async def _get_collection():
    """Lazily initialise ChromaDB client and collection."""
    global _chroma_client, _collection
    async with _chroma_lock:
        if _collection is not None:
            return _collection
        try:
            import chromadb
            from chromadb.config import Settings as ChromaSettings
            os.makedirs(CHROMA_DB_PATH, exist_ok=True)
            _chroma_client = chromadb.PersistentClient(
                path=CHROMA_DB_PATH,
                settings=ChromaSettings(anonymized_telemetry=False),
            )
            _collection = _chroma_client.get_or_create_collection(
                name=COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info(f"ChromaDB collection '{COLLECTION_NAME}' ready at {CHROMA_DB_PATH}")
        except Exception as e:
            logger.error(f"ChromaDB init failed: {e}")
            raise
    return _collection


# ---------------------------------------------------------------------------
# Embedding helper (reuses MiniLM singleton from query_analyzer)
# ---------------------------------------------------------------------------

async def _embed_texts(texts: List[str]) -> List[List[float]]:
    """Embed a list of texts using the shared MiniLM model. Returns list of float vectors."""
    from app.services.query_analyzer import _get_model
    model = await _get_model()
    loop = asyncio.get_event_loop()
    # Run CPU-bound encoding in executor to avoid blocking the event loop
    embeddings = await loop.run_in_executor(None, lambda: model.encode(texts, normalize_embeddings=True).tolist())
    return embeddings


# ---------------------------------------------------------------------------
# Chunking helper
# ---------------------------------------------------------------------------

def _chunk_text(text: str, chunk_size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_CHUNK_OVERLAP) -> List[str]:
    """Split text into overlapping chunks using langchain RecursiveCharacterTextSplitter."""
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        return splitter.split_text(text)
    except ImportError:
        # Simple fallback if langchain not installed
        words = text.split()
        chunks, start = [], 0
        while start < len(words):
            end = min(start + chunk_size // 5, len(words))  # ~5 chars/word average
            chunks.append(" ".join(words[start:end]))
            start += (chunk_size - overlap) // 5
        return chunks if chunks else [text]


# ---------------------------------------------------------------------------
# PDF / text extraction
# ---------------------------------------------------------------------------

def _extract_text(filename: str, content_bytes: bytes) -> str:
    """Extract plain text from .txt, .md, or .pdf files."""
    ext = os.path.splitext(filename.lower())[1]
    if ext == ".pdf":
        try:
            import io
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(content_bytes))
            pages = [page.extract_text() or "" for page in reader.pages]
            text = "\n\n".join(pages).strip()
            if not text:
                raise ValueError("PDF appears to be image-only or empty — no text extracted.")
            return text
        except ImportError:
            raise ValueError("pypdf not installed. Run: pip install pypdf")
    else:
        # .txt or .md — decode as UTF-8 with latin-1 fallback
        try:
            return content_bytes.decode("utf-8").strip()
        except UnicodeDecodeError:
            return content_bytes.decode("latin-1").strip()


# ---------------------------------------------------------------------------
# RAGService
# ---------------------------------------------------------------------------

class RAGService:
    """Vector retrieval service backed by ChromaDB + MiniLM embeddings."""

    @staticmethod
    async def ingest_document(
        filename: str,
        content_bytes: bytes,
        mime_type: Optional[str] = None,
    ) -> int:
        """
        Parse → chunk → embed → store document in ChromaDB.
        Returns the number of chunks stored.
        """
        # 1. Extract text
        text = _extract_text(filename, content_bytes)
        if not text:
            raise ValueError(f"No text content could be extracted from '{filename}'.")

        # 2. Chunk
        chunks = _chunk_text(text)
        if not chunks:
            raise ValueError(f"Document '{filename}' produced no chunks after splitting.")

        # 3. Embed all chunks (batch)
        embeddings = await _embed_texts(chunks)

        # 4. Build Chroma metadata and IDs
        doc_id = str(uuid.uuid4())
        chunk_ids = [f"{doc_id}_chunk_{i}" for i in range(len(chunks))]
        metadatas = [
            {
                "doc_id": doc_id,
                "filename": filename,
                "chunk_index": i,
                "total_chunks": len(chunks),
                "mime_type": mime_type or "text/plain",
            }
            for i in range(len(chunks))
        ]

        # 5. Upsert into ChromaDB
        collection = await _get_collection()
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, lambda: collection.upsert(
            ids=chunk_ids,
            embeddings=embeddings,
            documents=chunks,
            metadatas=metadatas,
        ))
        logger.info(f"Ingested '{filename}' → {len(chunks)} chunks (doc_id={doc_id})")
        return len(chunks)

    @staticmethod
    async def retrieve(
        prompt: str,
        top_k: int = 3,
        threshold: float = 0.35,
    ) -> List[RAGChunk]:
        """
        Embed prompt, query ChromaDB for top_k nearest chunks, filter by similarity threshold.
        Similarity = 1 - cosine_distance (Chroma returns distances in [0,2] for cosine).
        """
        collection = await _get_collection()

        # Check if collection has any documents
        loop = asyncio.get_event_loop()
        count = await loop.run_in_executor(None, lambda: collection.count())
        if count == 0:
            return []

        # Embed prompt
        prompt_embedding = (await _embed_texts([prompt]))[0]

        # Query ChromaDB
        n_results = min(top_k, count)
        results = await loop.run_in_executor(None, lambda: collection.query(
            query_embeddings=[prompt_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        ))

        chunks: List[RAGChunk] = []
        for i, (doc, meta, dist) in enumerate(zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        )):
            # Chroma cosine distance is in [0, 2]; convert to similarity [0, 1]
            similarity = max(0.0, 1.0 - dist / 2.0)
            if similarity >= threshold:
                chunks.append(RAGChunk(
                    chunk_id=results["ids"][0][i],
                    doc_id=meta.get("doc_id", ""),
                    filename=meta.get("filename", "unknown"),
                    text=doc,
                    similarity=round(similarity, 4),
                    chunk_index=meta.get("chunk_index", i),
                ))

        chunks.sort(key=lambda c: c.similarity, reverse=True)
        logger.info(f"RAG retrieved {len(chunks)}/{n_results} chunks above threshold {threshold} for prompt snippet: '{prompt[:60]}...'")
        return chunks

    @staticmethod
    async def list_documents() -> List[dict]:
        """Return distinct documents (by doc_id) stored in the collection."""
        collection = await _get_collection()
        loop = asyncio.get_event_loop()
        count = await loop.run_in_executor(None, lambda: collection.count())
        if count == 0:
            return []

        # Get all metadatas (up to 10k)
        result = await loop.run_in_executor(None, lambda: collection.get(
            limit=10000, include=["metadatas"]
        ))
        seen: dict = {}
        for meta in result["metadatas"]:
            doc_id = meta.get("doc_id", "")
            if doc_id and doc_id not in seen:
                seen[doc_id] = {
                    "doc_id": doc_id,
                    "filename": meta.get("filename", "unknown"),
                    "total_chunks": meta.get("total_chunks", "?"),
                    "mime_type": meta.get("mime_type", "text/plain"),
                }
        return list(seen.values())

    @staticmethod
    async def delete_document(doc_id: str) -> bool:
        """Delete all chunks belonging to doc_id. Returns True if any were deleted."""
        collection = await _get_collection()
        loop = asyncio.get_event_loop()
        try:
            result = await loop.run_in_executor(None, lambda: collection.get(
                where={"doc_id": doc_id}, include=["metadatas"]
            ))
            ids_to_delete = result.get("ids", [])
            if ids_to_delete:
                await loop.run_in_executor(None, lambda: collection.delete(ids=ids_to_delete))
                logger.info(f"Deleted {len(ids_to_delete)} chunks for doc_id={doc_id}")
                return True
        except Exception as e:
            logger.error(f"Delete doc_id={doc_id} failed: {e}")
        return False

    @staticmethod
    async def stats() -> dict:
        """Return collection stats for health endpoint."""
        try:
            collection = await _get_collection()
            loop = asyncio.get_event_loop()
            count = await loop.run_in_executor(None, lambda: collection.count())
            docs = await RAGService.list_documents()
            return {
                "available": True,
                "total_chunks": count,
                "total_documents": len(docs),
                "chroma_path": CHROMA_DB_PATH,
                "collection": COLLECTION_NAME,
            }
        except Exception as e:
            return {"available": False, "error": str(e)}


# ---------------------------------------------------------------------------
# Prompt augmentation helper
# ---------------------------------------------------------------------------

def build_augmented_prompt(original_prompt: str, chunks: List[RAGChunk]) -> str:
    """Prepend retrieved context to the user prompt for RAG-augmented generation."""
    if not chunks:
        return original_prompt
    context_lines = []
    for i, chunk in enumerate(chunks, 1):
        context_lines.append(
            f"[Source {i}: {chunk.filename} | Relevance: {chunk.similarity:.0%}]\n{chunk.text}"
        )
    context_block = "\n\n---\n\n".join(context_lines)
    return (
        f"Use the following retrieved knowledge base context to inform your answer.\n"
        f"Context:\n\n{context_block}\n\n"
        f"---\n\n"
        f"User Question: {original_prompt}"
    )
