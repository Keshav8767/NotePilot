"""LLM interaction for question answering."""

import requests
import config


def answer(question, results):
    """
    Generate an answer using the LLM based on retrieved passages.
    
    Args:
        question: User's question string
        results: List of dicts with 'page', 'text', and 'score' keys
        
    Returns:
        Answer string from the LLM
    """
    # Check if best result meets threshold
    if not results or results[0]['score'] < config.SIMILARITY_THRESHOLD:
        return "Not found in your notes."
    
    # Build context from retrieved passages
    context = ""
    for i, result in enumerate(results):
        context += f"[Passage {i+1}, Page {result['page']}]\n{result['text']}\n\n"
    
    # Create prompt
    prompt = f"""You are a helpful assistant that answers questions based only on the provided passages.

Instructions:
- Answer the question using ONLY information from the passages below
- Always cite the page numbers where you found the information
- If the passages do not contain enough information to answer the question, respond with: "Not found in your notes."

Passages:
{context}

Question: {question}

Answer:"""
    
    # Call Ollama API
    response = requests.post(
        f"{config.OLLAMA_BASE_URL}/api/generate",
        json={
            "model": config.LLM_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_ctx": 4096,
                "temperature": 0.7
            }
        }
    )
    
    result = response.json()
    
    # Handle potential error response
    if "error" in result:
        return f"Error: {result['error']}"
    
    return result.get("response", "").strip()


if __name__ == "__main__":
    from pdf_utils import extract_pages, chunk_pages
    from retriever import embed_chunks, search
    
    print("Loading PDF...")
    pages = extract_pages("data/notes.pdf")
    chunks = chunk_pages(pages)
    print(f"Loaded {len(chunks)} chunks from {len(pages)} pages")
    
    print("\nEmbedding chunks (this may take a minute)...")
    vectors = embed_chunks(chunks)
    print(f"Created embeddings with shape: {vectors.shape}")
    
    print("\n" + "="*50)
    print("NotePilot Q&A System")
    print("="*50)
    
    while True:
        question = input("\nEnter your question (or 'quit' to exit): ")
        
        if question.lower() in ['quit', 'exit', 'q']:
            break
        
        print("\nSearching...")
        results = search(question, chunks, vectors, k=config.TOP_K)
        
        print(f"Top result score: {results[0]['score']:.3f}")
        
        if results[0]['score'] < config.SIMILARITY_THRESHOLD:
            print(f"\nAnswer: Not found in your notes.")
            continue
        
        print("\nGenerating answer...")
        response = answer(question, results)
        
        print(f"\nAnswer: {response}")
        
        print("\n--- Source Passages ---")
        for i, result in enumerate(results):
            print(f"\nPassage {i+1} (Page {result['page']}, Score: {result['score']:.3f}):")
            print(result['text'][:200] + "..." if len(result['text']) > 200 else result['text'])
