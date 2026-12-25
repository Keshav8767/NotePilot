"""Streamlit UI for NotePilot Q&A system."""

import streamlit as st
import requests
from pdf_utils import extract_pages, chunk_pages
from retriever import embed_chunks, search
from llm import answer
import config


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


def main():
    st.set_page_config(page_title="NotePilot", page_icon="📚", layout="wide")
    
    st.title("📚 NotePilot")
    st.markdown("Ask questions from your PDF notes with source citations")
    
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
        st.header("Upload PDF")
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
        st.caption("**Configuration**")
        st.caption(f"LLM: {config.LLM_MODEL}")
        st.caption(f"Embeddings: {config.EMBEDDING_MODEL}")
        st.caption(f"Top-K: {config.TOP_K}")
        st.caption(f"Threshold: {config.SIMILARITY_THRESHOLD}")
    
    # Main area for Q&A
    if not uploaded_file:
        st.info("👈 Upload a PDF from the sidebar to get started")
        return
    
    if not st.session_state.chunks:
        return
    
    # Question input
    st.header("Ask a Question")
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
            st.subheader("Answer")
            st.markdown(response)
            
            # Display source passages
            st.divider()
            st.subheader("Source Passages")
            
            for i, result in enumerate(results):
                with st.expander(
                    f"📄 Passage {i+1} - Page {result['page']} (Score: {result['score']:.3f})"
                ):
                    st.write(result['text'])


if __name__ == "__main__":
    main()
