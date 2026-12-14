"""PDF ingestion, page-aware recursive chunking, and persistent ChromaDB indexing."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import chromadb
from dotenv import load_dotenv
from pypdf import PdfReader

load_dotenv()

DEFAULT_CHUNK_SIZE = 950
DEFAULT_CHUNK_OVERLAP = 150
MANIFEST_FILENAME = "index_manifest.json"


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest for a file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def clean_page_text(raw_text: str) -> str:
    """Normalize line endings and excessive whitespace while preserving paragraphs."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _looks_like_heading(paragraph: str) -> bool:
    """Heuristic to detect a standalone policy/section heading."""
    stripped = paragraph.strip()
    if not stripped or len(stripped) > 120:
        return False
    if "\n" in stripped:
        return False
    # Headings typically do not end with sentence-ending punctuation
    if stripped[-1] in ".!?":
        return False
    # Common heading patterns: numbered sections, ALL CAPS, or Title Case short lines
    if re.match(r"^(\d+(\.\d+)*|[A-Z]\.|Section\s+\d+|SECTION\s+\d+|Chapter\s+\d+)", stripped):
        return True
    if stripped.isupper() and len(stripped) >= 4:
        return True
    words = stripped.split()
    if 1 <= len(words) <= 12:
        return True
    return False


def _merge_headings_with_body(paragraphs: list[str]) -> list[str]:
    """Attach standalone headings to their following paragraph so they stay together."""
    merged: list[str] = []
    i = 0
    while i < len(paragraphs):
        current = paragraphs[i]
        if _looks_like_heading(current) and i + 1 < len(paragraphs):
            combined = f"{current}\n{paragraphs[i + 1]}"
            # Chain if multiple consecutive short heading lines appear
            j = i + 1
            while _looks_like_heading(paragraphs[j]) and j + 1 < len(paragraphs):
                j += 1
                combined = f"{combined}\n{paragraphs[j]}"
            merged.append(combined)
            i = j + 1
        else:
            merged.append(current)
            i += 1
    return merged


def _split_recursive(text: str, separators: list[str], chunk_size: int) -> list[str]:
    """Recursively split text into segments <= chunk_size using ordered separators."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    if not separators:
        # Hard character split as final fallback
        return [text[i : i + chunk_size].strip() for i in range(0, len(text), chunk_size) if text[i : i + chunk_size].strip()]

    sep = separators[0]
    remaining_seps = separators[1:]

    if sep == "":
        return [text[i : i + chunk_size].strip() for i in range(0, len(text), chunk_size) if text[i : i + chunk_size].strip()]

    parts = text.split(sep) if sep != r"(?<=[.!?])\s+" else re.split(sep, text)
    if len(parts) == 1:
        return _split_recursive(text, remaining_seps, chunk_size)

    segments: list[str] = []
    current = ""
    joiner = " " if sep == r"(?<=[.!?])\s+" else sep

    for part in parts:
        part = part.strip()
        if not part:
            continue
        if len(part) > chunk_size:
            if current:
                segments.append(current)
                current = ""
            segments.extend(_split_recursive(part, remaining_seps, chunk_size))
            continue

        candidate = f"{current}{joiner}{part}" if current else part
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                segments.append(current)
            current = part

    if current:
        segments.append(current)

    return segments


def chunk_page_text(
    page_text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split a single page's text into overlapping chunks without crossing page boundaries."""
    if not page_text.strip():
        return []

    raw_paragraphs = [p.strip() for p in page_text.split("\n\n") if p.strip()]
    paragraphs = _merge_headings_with_body(raw_paragraphs)
    normalized_text = "\n\n".join(paragraphs)

    separators = ["\n\n", "\n", r"(?<=[.!?])\s+", " ", ""]
    base_segments = _split_recursive(normalized_text, separators, chunk_size)

    if chunk_overlap <= 0 or len(base_segments) <= 1:
        return base_segments

    chunks: list[str] = []
    for idx, seg in enumerate(base_segments):
        if idx == 0:
            chunks.append(seg)
            continue

        prev = base_segments[idx - 1]
        if len(prev) <= chunk_overlap:
            overlap_prefix = prev
        else:
            tail = prev[-chunk_overlap:]
            # Snap overlap start to a word boundary so we don't cut mid-word
            space_pos = tail.find(" ")
            overlap_prefix = tail[space_pos + 1 :].strip() if space_pos != -1 else tail.strip()

        if overlap_prefix and len(overlap_prefix) + 1 + len(seg) <= chunk_size + chunk_overlap:
            combined = f"{overlap_prefix}\n{seg}"
        else:
            combined = seg
        chunks.append(combined)

    return chunks


def extract_and_chunk_pdf(
    pdf_path: Path,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> tuple[list[dict[str, Any]], int]:
    """Extract all pages from PDF and return page-aware chunks + total page count."""
    reader = PdfReader(str(pdf_path))
    total_pages = len(reader.pages)
    source_name = pdf_path.name
    all_chunks: list[dict[str, Any]] = []

    for page_idx, page in enumerate(reader.pages):
        page_number = page_idx + 1  # Preserve 1-based page number
        raw_text = page.extract_text() or ""
        cleaned_text = clean_page_text(raw_text)
        if not cleaned_text:
            continue

        page_chunks = chunk_page_text(cleaned_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for chunk_idx, chunk_text in enumerate(page_chunks, start=1):
            chunk_id = f"{source_name}_p{page_number:02d}_c{chunk_idx:02d}"
            all_chunks.append(
                {
                    "id": chunk_id,
                    "text": chunk_text,
                    "metadata": {
                        "source": source_name,
                        "page": page_number,
                        "chunk_id": chunk_id,
                    },
                }
            )

    return all_chunks, total_pages


def get_chroma_client(db_dir: str | Path | None = None) -> chromadb.PersistentClient:
    """Create a persistent ChromaDB client."""
    resolved_dir = Path(db_dir or os.getenv("CHROMA_DB_DIR", "./chroma_db"))
    resolved_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(resolved_dir))


def _load_manifest(manifest_path: Path) -> dict[str, Any] | None:
    if not manifest_path.exists():
        return None
    try:
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _save_manifest(manifest_path: Path, data: dict[str, Any]) -> None:
    manifest_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def ingest_pdf(
    pdf_path: str | Path | None = None,
    db_dir: str | Path | None = None,
    collection_name: str | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Ingest PDF into persistent ChromaDB, skipping rebuild if fingerprint & config match."""
    resolved_pdf = Path(pdf_path or os.getenv("PDF_PATH", "novapay_global_hr_manual_50p.pdf"))
    if not resolved_pdf.exists():
        raise FileNotFoundError(f"PDF file not found: {resolved_pdf}")

    resolved_db_dir = Path(db_dir or os.getenv("CHROMA_DB_DIR", "./chroma_db"))
    resolved_collection = collection_name or os.getenv("CHROMA_COLLECTION", "novapay_hr_policy")
    embedding_provider = os.getenv("EMBEDDING_PROVIDER", "chromadb_default")

    pdf_sha256 = compute_file_sha256(resolved_pdf)
    expected_config = {
        "source": resolved_pdf.name,
        "pdf_sha256": pdf_sha256,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "embedding_provider": embedding_provider,
        "collection_name": resolved_collection,
    }

    manifest_path = resolved_db_dir / MANIFEST_FILENAME
    client = get_chroma_client(resolved_db_dir)

    existing_manifest = _load_manifest(manifest_path)
    existing_collections = [c.name for c in client.list_collections()]

    if (
        not force_rebuild
        and existing_manifest is not None
        and resolved_collection in existing_collections
        and existing_manifest.get("config") == expected_config
    ):
        collection = client.get_collection(name=resolved_collection)
        count = collection.count()
        if count > 0 and count == existing_manifest.get("chunk_count"):
            return {
                "status": "reused",
                "collection": resolved_collection,
                "total_pages": existing_manifest.get("total_pages", 0),
                "chunk_count": count,
                "pdf_sha256": pdf_sha256,
            }

    # Rebuild collection cleanly to prevent duplicate chunks
    if resolved_collection in existing_collections:
        client.delete_collection(name=resolved_collection)

    collection = client.create_collection(
        name=resolved_collection,
        metadata={"hnsw:space": "cosine"},
    )

    chunks, total_pages = extract_and_chunk_pdf(
        resolved_pdf,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    batch_size = 64
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        collection.add(
            ids=[item["id"] for item in batch],
            documents=[item["text"] for item in batch],
            metadatas=[item["metadata"] for item in batch],
        )

    _save_manifest(
        manifest_path,
        {
            "config": expected_config,
            "total_pages": total_pages,
            "chunk_count": len(chunks),
        },
    )

    return {
        "status": "rebuilt",
        "collection": resolved_collection,
        "total_pages": total_pages,
        "chunk_count": len(chunks),
        "pdf_sha256": pdf_sha256,
    }


if __name__ == "__main__":
    summary = ingest_pdf()
    print(json.dumps(summary, indent=2))

