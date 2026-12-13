"""Streamlit UI for the PDF Question-Answering RAG application."""

from __future__ import annotations

import os
import streamlit as st

from rag import (
    DEFAULT_MIN_SCORE,
    DEFAULT_STORAGE_DIR,
    DEFAULT_TOP_K,
    PDFVectorStore,
    RetrievedChunk,
    answer_question,
)

st.set_page_config(
    page_title="AI Document Assistant (PDF RAG)",
    page_icon="📄",
    layout="wide",
)


@st.cache_resource
def get_vector_store() -> PDFVectorStore:
    """Load or initialize the persisted FAISS vector store once per server process."""
    return PDFVectorStore(storage_dir=DEFAULT_STORAGE_DIR)


def render_source_cards(sources: list[RetrievedChunk]) -> None:
    """Render expandable source cards beneath an assistant response."""
    if not sources:
        return
    st.caption(f"Sources ({len(sources)} retrieved)")
    for item in sources:
        chunk = item.chunk
        label = (
            f"[{item.rank}] {chunk.source} — Page {chunk.page} "
            f"(similarity: {item.score:.3f})"
        )
        with st.expander(label, expanded=False):
            col1, col2, col3 = st.columns(3)
            col1.markdown(f"**File:** `{chunk.source}`")
            col2.markdown(f"**Page:** {chunk.page}")
            col3.markdown(f"**Score:** `{item.score:.4f}`")
            st.markdown("---")
            st.write(chunk.text)


def main() -> None:
    store = get_vector_store()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    with st.sidebar:
        st.header("Documents & Settings")

        if not os.getenv("ANTHROPIC_API_KEY"):
            st.warning(
                "ANTHROPIC_API_KEY is not set in the environment. "
                "Set it before asking questions."
            )

        uploaded_files = st.file_uploader(
            "Upload PDF files",
            type=["pdf"],
            accept_multiple_files=True,
            help="Uploaded PDFs are extracted page-by-page, chunked, embedded, and persisted locally.",
        )

        if uploaded_files:
            with st.spinner("Indexing uploaded PDFs..."):
                for uploaded in uploaded_files:
                    try:
                        summary = store.add_pdf(uploaded, source_name=uploaded.name)
                        if not summary["skipped"]:
                            if summary["chunks"] > 0:
                                st.success(
                                    f"Indexed **{summary['source']}**: "
                                    f"{summary['pages']} pages, {summary['chunks']} chunks."
                                )
                            else:
                                st.warning(
                                    f"No extractable text found in **{summary['source']}**."
                                )
                    except Exception as exc:
                        st.error(f"Failed to index {uploaded.name}: {exc}")

        st.divider()
        st.subheader("Retrieval Settings")
        top_k = st.slider(
            "Top-K passages",
            min_value=1,
            max_value=10,
            value=DEFAULT_TOP_K,
            step=1,
        )
        min_score = st.slider(
            "Minimum similarity score",
            min_value=0.0,
            max_value=1.0,
            value=DEFAULT_MIN_SCORE,
            step=0.05,
        )

        st.divider()
        st.subheader("Persisted Index")
        total_chunks = store.index.ntotal if store.index is not None else 0
        st.write(
            f"**Documents:** {len(store.indexed_files)} | **Chunks:** {total_chunks}"
        )

        if store.indexed_files:
            for meta in store.indexed_files.values():
                st.caption(
                    f"• {meta['source']} ({meta['pages']} pages, {meta['chunks']} chunks)"
                )

            if st.button("Clear Persisted Index", use_container_width=True):
                store.clear()
                st.session_state.messages = []
                st.rerun()

    st.title("AI Document Assistant (PDF RAG)")
    st.caption(
        "Ask questions grounded in your uploaded PDFs with page-level inline citations."
    )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                render_source_cards(msg["sources"])

    if prompt := st.chat_input("Ask a question about your PDFs..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            if store.index is None or store.index.ntotal == 0:
                reply = "Please upload at least one text-based PDF in the sidebar first."
                st.info(reply)
                st.session_state.messages.append(
                    {"role": "assistant", "content": reply, "sources": []}
                )
            else:
                with st.spinner("Searching documents and generating answer..."):
                    try:
                        answer, sources = answer_question(
                            store=store,
                            question=prompt,
                            top_k=top_k,
                            min_score=min_score,
                        )
                        st.markdown(answer)
                        render_source_cards(sources)
                        st.session_state.messages.append(
                            {
                                "role": "assistant",
                                "content": answer,
                                "sources": sources,
                            }
                        )
                    except Exception as exc:
                        err_msg = f"Error generating answer: {exc}"
                        st.error(err_msg)
                        st.session_state.messages.append(
                            {"role": "assistant", "content": err_msg, "sources": []}
                        )


if __name__ == "__main__":
    main()
