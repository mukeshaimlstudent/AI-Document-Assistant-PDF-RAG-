"""Test script that generates a multi-page sample PDF, indexes it, verifies disk persistence, and checks page-accurate retrieval."""

from __future__ import annotations

import tempfile
from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from rag import PDFVectorStore, extract_pdf_pages, format_context, split_text


def create_sample_pdf(pdf_path: Path) -> None:
    """Create a 3-page sample PDF with distinct topics on each page."""
    c = canvas.Canvas(str(pdf_path), pagesize=letter)
    pages_content = [
        [
            "Page 1: Remote Work & Equipment Policy",
            "Full-time employees are eligible for a $1,200 annual home office stipend.",
            "The stipend covers ergonomic chairs, external monitors, and desk lighting.",
            "Core team collaboration hours run from 10:00 AM to 3:00 PM UTC Monday through Friday.",
        ],
        [
            "Page 2: Cloud Infrastructure Architecture",
            "Our primary transactional database runs on PostgreSQL 16 in the us-east-1 region.",
            "Read replicas are deployed across two availability zones for fault tolerance.",
            "Automated daily encrypted backups are retained in cold storage for 35 days.",
        ],
        [
            "Page 3: Incident Response Runbook",
            "Severity-1 production outages require paging the primary on-call engineer within 10 minutes.",
            "The incident commander opens a dedicated bridge channel and posts status updates every 30 minutes.",
            "Blameless post-mortem documents must be published within 48 hours of resolution.",
        ],
    ]

    for lines in pages_content:
        y = 740
        for line in lines:
            c.drawString(72, y, line)
            y -= 24
        c.showPage()
    c.save()


def run_tests() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        sample_pdf = tmp_path / "company_handbook.pdf"
        store_dir = tmp_path / "rag_storage"

        create_sample_pdf(sample_pdf)

        # 1. Verify page-by-page extraction with metadata
        pages = extract_pdf_pages(sample_pdf)
        assert len(pages) == 3, f"Expected 3 pages, got {len(pages)}"
        assert pages[0][0] == "company_handbook.pdf"
        assert [p[1] for p in pages] == [1, 2, 3]

        # 2. Verify sentence-aware chunking with overlap
        long_text = " ".join(
            f"Sentence number {i} explains a specific rule in the engineering handbook."
            for i in range(1, 35)
        )
        chunks = split_text(long_text, chunk_size=800, overlap=150)
        assert len(chunks) >= 2, "Expected long text to split into multiple chunks"
        for ch in chunks:
            assert len(ch) <= 800, f"Chunk exceeded 800 chars: {len(ch)}"
            assert ch.endswith("."), f"Expected chunk to end on a sentence boundary: {ch!r}"

        # 3. Index sample PDF and persist to disk
        store = PDFVectorStore(storage_dir=store_dir)
        summary = store.add_pdf(sample_pdf)
        assert summary["pages"] == 3
        assert summary["chunks"] == 3
        assert summary["skipped"] is False
        assert (store_dir / "index.faiss").exists()
        assert (store_dir / "metadata.json").exists()

        # Duplicate upload should be skipped cleanly
        dup_summary = store.add_pdf(sample_pdf)
        assert dup_summary["skipped"] is True

        # 4. Reload a fresh store instance from disk (persistence check)
        reloaded_store = PDFVectorStore(storage_dir=store_dir)
        assert reloaded_store.index is not None
        assert reloaded_store.index.ntotal == 3

        # 5. Verify retrieval returns the right page for each topic
        test_queries = [
            ("How much is the annual home office stipend?", 1),
            ("Which database engine and region are used for primary storage?", 2),
            ("Within how many hours must a blameless post-mortem be published?", 3),
        ]

        for query, expected_page in test_queries:
            results = reloaded_store.retrieve(query, top_k=2, min_score=0.20)
            assert results, f"No results returned for query: {query}"
            top = results[0]
            assert top.chunk.source == "company_handbook.pdf"
            assert top.chunk.page == expected_page, (
                f"Query {query!r} expected page {expected_page}, got page {top.chunk.page} "
                f"(score={top.score:.4f})"
            )
            print(
                f"[PASS] Query: {query!r} -> Page {top.chunk.page} "
                f"(score={top.score:.4f}, source={top.chunk.source})"
            )

        # 6. Verify relevance cutoff filters out unrelated high-threshold queries
        strict_results = reloaded_store.retrieve(
            "What is the recipe for chocolate chip cookies?",
            top_k=3,
            min_score=0.50,
        )
        assert strict_results == [], f"Expected cutoff to filter unrelated query, got {strict_results}"
        print("[PASS] Minimum relevance score cutoff filtered unrelated query.")

        # 7. Verify numbered context formatting
        sample_results = reloaded_store.retrieve("home office stipend", top_k=1, min_score=0.2)
        formatted = format_context(sample_results)
        assert formatted.startswith("[1] (Source: company_handbook.pdf, Page 1)")
        print("[PASS] Numbered context formatting verified.")

    print("\nAll RAG retrieval & persistence tests passed!")


if __name__ == "__main__":
    run_tests()
