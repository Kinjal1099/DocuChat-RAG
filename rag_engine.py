"""
Simple, beginner-friendly RAG engine using:
- pypdf for PDF text extraction
- Google Gemini API (google-genai SDK) for embeddings and answers
- ChromaDB (in-memory per session) for vector search

Why in-memory ChromaDB?
On Streamlit Community Cloud, multiple users share the same server.
Using an isolated EphemeralClient collection per session keeps each
user's uploaded PDFs private and avoids filesystem/SQLite lock errors.
(For local persistence across restarts, you can swap EphemeralClient
with chromadb.PersistentClient(path="./chroma_db").)
"""

from __future__ import annotations

import hashlib
import io
import re
import sys
import uuid
from dataclasses import dataclass
from typing import Iterator

# Compatibility shim: only activates if pysqlite3-binary is installed
# on Linux hosts whose system SQLite is older than ChromaDB requires.
try:
    __import__("pysqlite3")
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

import chromadb
from google import genai
from google.genai import types
from pypdf import PdfReader

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSIONS = 768
EMBED_BATCH_SIZE = 40

DEFAULT_CHAT_MODEL = "gemini-3.5-flash-lite"
AVAILABLE_CHAT_MODELS = [
    "gemini-3.5-flash-lite",
]

SYSTEM_INSTRUCTION = """You are DocuChat, a helpful and accurate PDF research assistant.
Answer the user's question using ONLY the provided document excerpts.

Guidelines:
1. Be clear, concise, and well-structured (use bullet points or short paragraphs when helpful).
2. Cite sources inline whenever you state a fact from the documents, using the format:
   [filename, p. X]
3. If the provided excerpts do not contain enough information to answer the question,
   say clearly: "I couldn't find that information in the uploaded PDF(s)."
   Do not invent facts or cite pages that are not in the excerpts.
4. For follow-up questions, use the recent conversation history only to understand what
   the user is referring to, while grounding factual claims in the document excerpts.
"""


@dataclass
class DocumentInfo:
    """Metadata stored for each indexed PDF."""

    doc_id: str
    filename: str
    size_bytes: int
    page_count: int
    chunk_count: int


@dataclass
class RetrievedChunk:
    """A single matching passage returned from ChromaDB."""

    text: str
    filename: str
    page: int
    chunk_index: int
    score: float  # 0.0 to 1.0 (higher is more relevant)


def compute_file_hash(file_bytes: bytes) -> str:
    """Return a short SHA-256 hash to prevent indexing duplicate PDFs."""
    return hashlib.sha256(file_bytes).hexdigest()[:16]


def clean_text(text: str) -> str:
    """Normalize whitespace and strip stray null bytes from extracted PDF text."""
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pdf_pages(file_bytes: bytes) -> tuple[int, list[tuple[int, str]]]:
    """Extract (page_number, cleaned_text) pairs from a PDF file.

    Returns:
        (total_page_count, list_of_non_empty_pages)
    """
    reader = PdfReader(io.BytesIO(file_bytes))
    total_pages = len(reader.pages)
    pages: list[tuple[int, str]] = []

    for page_idx, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = clean_text(raw_text)
        if cleaned:
            pages.append((page_idx, cleaned))

    return total_pages, pages


def split_text(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[str]:
    """Split text into overlapping chunks, preferring natural boundaries."""
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunk_overlap = min(chunk_overlap, max(0, chunk_size // 3))
    chunks: list[str] = []
    start = 0
    length = len(text)
    separators = ("\n\n", ". ", "\n", " ")

    while start < length:
        end = min(start + chunk_size, length)

        if end < length:
            # Look backward from `end` for a clean break point past the halfway mark
            min_split = start + chunk_size // 2
            best_split = -1
            for sep in separators:
                pos = text.rfind(sep, min_split, end)
                if pos != -1:
                    best_split = pos + len(sep)
                    break
            if best_split != -1:
                end = best_split

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= length:
            break

        next_start = max(start + 1, end - chunk_overlap)
        start = next_start

    return chunks


def _build_client(api_key: str) -> genai.Client:
    """Create a Google GenAI SDK client."""
    if not api_key or not api_key.strip():
        raise ValueError("Please provide a valid Google Gemini API key.")
    return genai.Client(api_key=api_key.strip())


def embed_texts(
    api_key: str,
    texts: list[str],
    task_type: str = "RETRIEVAL_DOCUMENT",
) -> list[list[float]]:
    """Generate Gemini embeddings in batches."""
    client = _build_client(api_key)
    all_embeddings: list[list[float]] = []

    config = types.EmbedContentConfig(
        task_type=task_type,
        output_dimensionality=EMBEDDING_DIMENSIONS,
    )

    for i in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[i : i + EMBED_BATCH_SIZE]
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=batch,
            config=config,
        )
        all_embeddings.extend([emb.values for emb in response.embeddings])

    return all_embeddings


class PDFVectorStore:
    """Per-session ChromaDB collection holding embedded PDF chunks."""

    def __init__(self) -> None:
        self._client = chromadb.EphemeralClient()
        self._collection_name = f"pdf_rag_{uuid.uuid4().hex[:12]}"
        self._collection = self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self.documents: dict[str, DocumentInfo] = {}

    def has_document(self, doc_id: str) -> bool:
        return doc_id in self.documents

    def index_pdf(
        self,
        api_key: str,
        filename: str,
        file_bytes: bytes,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> tuple[DocumentInfo, bool]:
        """Extract, chunk, embed, and store a PDF in ChromaDB.

        Returns:
            (DocumentInfo, was_newly_added)
        """
        doc_id = compute_file_hash(file_bytes)
        if doc_id in self.documents:
            return self.documents[doc_id], False

        total_pages, pages = extract_pdf_pages(file_bytes)
        if not pages:
            raise ValueError(
                f"Could not extract selectable text from '{filename}'. "
                "Scanned or image-only PDFs are not supported without OCR."
            )

        ids: list[str] = []
        texts: list[str] = []
        metadatas: list[dict[str, str | int]] = []

        chunk_counter = 0
        for page_num, page_text in pages:
            page_chunks = split_text(
                page_text,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            for chunk_text in page_chunks:
                ids.append(f"{doc_id}_{chunk_counter}")
                texts.append(chunk_text)
                metadatas.append(
                    {
                        "doc_id": doc_id,
                        "filename": filename,
                        "page": page_num,
                        "chunk_index": chunk_counter,
                    }
                )
                chunk_counter += 1

        if not texts:
            raise ValueError(f"No readable text chunks were created from '{filename}'.")

        embeddings = embed_texts(api_key, texts, task_type="RETRIEVAL_DOCUMENT")

        self._collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )

        info = DocumentInfo(
            doc_id=doc_id,
            filename=filename,
            size_bytes=len(file_bytes),
            page_count=total_pages,
            chunk_count=len(texts),
        )
        self.documents[doc_id] = info
        return info, True

    def remove_document(self, doc_id: str) -> None:
        """Delete a single PDF's chunks from the vector store."""
        if doc_id not in self.documents:
            return
        self._collection.delete(where={"doc_id": doc_id})
        del self.documents[doc_id]

    def clear(self) -> None:
        """Reset the entire vector store for this session."""
        try:
            self._client.delete_collection(name=self._collection_name)
        except Exception:
            pass
        self._collection_name = f"pdf_rag_{uuid.uuid4().hex[:12]}"
        self._collection = self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self.documents.clear()

    @property
    def total_chunks(self) -> int:
        return sum(doc.chunk_count for doc in self.documents.values())

    @property
    def total_pages(self) -> int:
        return sum(doc.page_count for doc in self.documents.values())

    def retrieve(
        self,
        api_key: str,
        query: str,
        top_k: int = 4,
    ) -> list[RetrievedChunk]:
        """Find the top-k most relevant document chunks for a query."""
        if not self.documents or self._collection.count() == 0:
            return []

        query_embedding = embed_texts(
            api_key=api_key,
            texts=[query],
            task_type="RETRIEVAL_QUERY",
        )[0]

        n_results = min(top_k, self._collection.count())
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        chunks: list[RetrievedChunk] = []
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]

        for text, meta, dist in zip(docs, metas, dists):
            # Chroma cosine distance is in [0, 2]; smaller distance = closer match.
            similarity = max(0.0, min(1.0, 1.0 - float(dist)))
            chunks.append(
                RetrievedChunk(
                    text=text,
                    filename=str(meta.get("filename", "Document")),
                    page=int(meta.get("page", 1)),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    score=similarity,
                )
            )

        return chunks


def _format_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks with explicit source labels for Gemini."""
    sections = []
    for idx, chunk in enumerate(chunks, start=1):
        sections.append(
            f"[Excerpt {idx} | Source: {chunk.filename}, p. {chunk.page} "
            f"| Match: {chunk.score * 100:.0f}%]\n{chunk.text}"
        )
    return "\n\n---\n\n".join(sections)


def _format_history(chat_history: list[dict], max_turns: int = 6) -> str:
    """Include recent conversation turns to support follow-up questions."""
    recent = chat_history[-max_turns:]
    if not recent:
        return ""
    lines = []
    for msg in recent:
        role = "User" if msg.get("role") == "user" else "Assistant"
        content = str(msg.get("content", "")).strip()
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines)


def stream_answer(
    api_key: str,
    question: str,
    chunks: list[RetrievedChunk],
    chat_history: list[dict],
    model: str = DEFAULT_CHAT_MODEL,
) -> Iterator[str]:
    """Stream a grounded answer from Gemini based on retrieved PDF excerpts."""
    if not chunks:
        yield (
            "I couldn't find any indexed content to search yet. "
            "Please upload and process a PDF first."
        )
        return

    client = _build_client(api_key)
    context_block = _format_context(chunks)
    history_block = _format_history(chat_history)

    prompt_parts = [f"Document Excerpts:\n{context_block}"]
    if history_block:
        prompt_parts.append(f"Recent Conversation:\n{history_block}")
    prompt_parts.append(f"User Question: {question}")
    prompt_parts.append(
        "Answer using only the document excerpts above and cite sources inline "
        "as [filename, p. X]."
    )
    user_prompt = "\n\n".join(prompt_parts)

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        temperature=0.2,
    )

    response_stream = client.models.generate_content_stream(
        model=model,
        contents=user_prompt,
        config=config,
    )

    for chunk in response_stream:
        text = getattr(chunk, "text", None)
        if text:
            yield text


def format_chat_markdown(messages: list[dict], doc_names: list[str]) -> str:
    """Export the conversation history and sources as a clean Markdown report."""
    lines = ["# DocuChat — Conversation Export", ""]
    if doc_names:
        lines.append(f"**Indexed PDFs:** {', '.join(doc_names)}")
        lines.append("")
    lines.append("---")
    lines.append("")

    for msg in messages:
        role_label = "You" if msg["role"] == "user" else "DocuChat"
        lines.append(f"### {role_label}")
        lines.append(msg["content"])
        sources = msg.get("sources") or []
        if sources:
            lines.append("")
            lines.append("**References:**")
            for src in sources:
                lines.append(
                    f"- `{src['filename']}` — Page {src['page']} "
                    f"({src['score'] * 100:.0f}% match)"
                )
        lines.append("")

    return "\n".join(lines)
