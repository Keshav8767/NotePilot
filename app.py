"""Streamlit UI for NotePilot Q&A system."""

import streamlit as st
import requests
from pdf_utils import extract_pages, chunk_pages
from retriever import embed_chunks, search
from llm import answer
import config


# Look and feel: a ruled notebook page with a red margin line
STYLE = """
<style>
.block-container { max-width: 900px; padding-top: 3.5rem; }

.hero {
    background: repeating-linear-gradient(#fffdf5 0 31px, #cfe0f5 31px 32px);
    border-radius: 12px;
    border: 1px solid #cfe0f5;
    border-left: 6px solid #e5645a;
    padding: 32px 28px;
    margin-bottom: 24px;
}
.hero .name {
    font-family: Georgia, serif;
    font-size: 2.6rem;
    font-weight: 700;
    line-height: 64px;
    color: #1d3461;
}
.hero .tagline {
    font-size: 1.05rem;
    line-height: 32px;
    color: #33415c;
}
.hero mark {
    background: #ffe66d;
    color: #1d3461;
    padding: 1px 6px;
    border-radius: 3px;
}

[data-testid="stExpander"] details { border-left: 4px solid #f2c94c; }
</style>
"""

HERO = """
<div class="hero">
    <div class="name">📚 NotePilot</div>
    <div class="tagline">Ask questions from your PDF notes with <mark>source citations</mark></div>
</div>
"""


def check_ollama():
    """Check if Ollama is running."""
    try:
        response = requests.get(f"{config.OLLAMA_BASE_URL}/api/tags", timeout=2)
        return response.status_code == 200
    except requests.exceptions.RequestException:
        return False


def process_pdf(pdf_file):
    """Extract and chunk a PDF, returning chunks or error message."""
    try:
        pages = extract_pages(pdf_file)

        if not pages:
            return None, "This PDF appears to be scanned or contains no readable text. Please use a PDF with text content."

        chunks = chunk_pages(pages)
        return chunks, None

    except Exception as e:
        return None, f"Error processing PDF: {str(e)}"


def show_welcome():
    """Show the three steps to get started."""
    st.info("👈 Upload a PDF from the sidebar to get started")

    steps = [
        ("📤 Upload", "Add your notes as a text-based PDF."),
        ("💬 Ask", "Type a question in your own words."),
        ("🔎 Verify", "Check the answer against the source pages."),
    ]
    for column, (title, text) in zip(st.columns(3), steps):
        with column, st.container(border=True):
            st.markdown(f"#### {title}")
            st.caption(text)


def main():
    st.set_page_config(page_title="NotePilot", page_icon="📚", layout="wide")

    st.markdown(STYLE, unsafe_allow_html=True)
    st.markdown(HERO, unsafe_allow_html=True)

    # Check Ollama connection
    if not check_ollama():
        st.error("⚠️ Ollama is not running. Please start Ollama and refresh this page.")
        st.info("Start Ollama by running `ollama serve` in your terminal.")
        return

    # Initialize session state
    if "chunks" not in st.session_state:
        st.session_state.chunks = None
    if "vectors" not in st.session_state:
        st.session_state.vectors = None
    if "pdf_hash" not in st.session_state:
        st.session_state.pdf_hash = None

    # Sidebar for PDF upload
    with st.sidebar:
        st.header("📂 Your notes")
        uploaded_file = st.file_uploader(
            "Choose a PDF file",
            type="pdf",
            help="Upload your notes PDF to start asking questions"
        )

        if uploaded_file:
            # Check if this is a new or changed file
            current_hash = hash(uploaded_file.getvalue())

            if st.session_state.pdf_hash != current_hash:
                st.session_state.pdf_hash = current_hash

                with st.spinner("Processing PDF..."):
                    chunks, error = process_pdf(uploaded_file)

                    if error:
                        st.error(error)
                        st.session_state.chunks = None
                        st.session_state.vectors = None
                    else:
                        st.session_state.chunks = chunks
                        st.success(f"✅ Loaded {len(chunks)} chunks")

                        with st.spinner("Embedding chunks (this may take a minute)..."):
                            st.session_state.vectors = embed_chunks(chunks)

                        st.success(f"✅ Embeddings ready!")
            else:
                st.info(f"📄 Using cached embeddings ({len(st.session_state.chunks)} chunks)")

        # Show configuration
        st.divider()
        with st.expander("⚙️ Configuration"):
            st.caption(f"LLM: {config.LLM_MODEL}")
            st.caption(f"Embeddings: {config.EMBEDDING_MODEL}")
            st.caption(f"Top-K: {config.TOP_K}")
            st.caption(f"Threshold: {config.SIMILARITY_THRESHOLD}")

    # Main area for Q&A
    if not uploaded_file:
        show_welcome()
        return

    if not st.session_state.chunks:
        return

    # Question input
    st.subheader("💬 Ask a question")
    question = st.text_input(
        "Enter your question:",
        placeholder="e.g., What is polymorphism?",
        label_visibility="collapsed"
    )

    if question:
        with st.spinner("Searching..."):
            results = search(
                question,
                st.session_state.chunks,
                st.session_state.vectors,
                k=config.TOP_K
            )

        # Check if results meet threshold
        if results[0]['score'] < config.SIMILARITY_THRESHOLD:
            st.warning("🔍 Not found in your notes.")
            st.caption(f"Best match score: {results[0]['score']:.3f} (threshold: {config.SIMILARITY_THRESHOLD})")
        else:
            with st.spinner("Generating answer..."):
                response = answer(question, results)

            # Display answer
            with st.container(border=True):
                st.subheader("✨ Answer")
                st.markdown(response)

            # Display source passages
            st.subheader("📑 Source passages")

            for i, result in enumerate(results):
                with st.expander(
                    f"📄 Passage {i+1} - Page {result['page']} (Score: {result['score']:.3f})"
                ):
                    # Bar shows the similarity score (not a confidence percentage)
                    st.progress(min(max(result['score'], 0.0), 1.0))
                    st.write(result['text'])


if __name__ == "__main__":
    main()