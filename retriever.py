"""Retrieval logic using embeddings and cosine similarity."""

import numpy as np
import requests
import config


def embed_chunks(chunks):
    """
    Generate embeddings for all chunks using Ollama.
    
    Args:
        chunks: List of dicts with 'page' and 'text' keys
        
    Returns:
        NumPy array of shape (num_chunks, embedding_dim)
    """
    embeddings = []
    
    for i, chunk in enumerate(chunks):
        # Add document prefix as recommended by nomic-embed-text
        text = f"search_document: {chunk['text']}"
        
        # Call Ollama API
        response = requests.post(
            f"{config.OLLAMA_BASE_URL}/api/embeddings",
            json={
                "model": config.EMBEDDING_MODEL,
                "prompt": text
            }
        )
        
        embedding = response.json()["embedding"]
        embeddings.append(embedding)
        
        if (i + 1) % 10 == 0:
            print(f"Embedded {i + 1}/{len(chunks)} chunks...")
    
    return np.array(embeddings)


def search(question, chunks, vectors, k=3):
    """
    Find top k most relevant chunks for a question using cosine similarity.
    
    Args:
        question: User's question string
        chunks: List of chunk dicts
        vectors: NumPy array of chunk embeddings
        k: Number of results to return
        
    Returns:
        List of dicts with 'page', 'text', and 'score' keys
    """
    # Add query prefix as recommended by nomic-embed-text
    query_text = f"search_query: {question}"
    
    # Get question embedding
    response = requests.post(
        f"{config.OLLAMA_BASE_URL}/api/embeddings",
        json={
            "model": config.EMBEDDING_MODEL,
            "prompt": query_text
        }
    )
    
    query_vector = np.array(response.json()["embedding"])
    
    # Compute cosine similarity: dot product of normalized vectors
    # Normalize vectors to unit length (divide by L2 norm)
    vectors_norm = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    query_norm = query_vector / np.linalg.norm(query_vector)
    
    # Dot product of normalized vectors = cosine similarity
    similarities = np.dot(vectors_norm, query_norm)
    
    # Get top k indices (argsort returns ascending, so reverse with [::-1])
    top_indices = np.argsort(similarities)[::-1][:k]
    
    # Build results with scores
    results = []
    for idx in top_indices:
        results.append({
            'page': chunks[idx]['page'],
            'text': chunks[idx]['text'],
            'score': float(similarities[idx])
        })
    
    return results


if __name__ == "__main__":
    from pdf_utils import extract_pages, chunk_pages
    
    print("Loading PDF...")
    pages = extract_pages("data/notes.pdf")
    chunks = chunk_pages(pages)
    print(f"Loaded {len(chunks)} chunks from {len(pages)} pages")
    
    print("\nEmbedding chunks (this may take a minute)...")
    vectors = embed_chunks(chunks)
    print(f"Created embeddings with shape: {vectors.shape}")
    
    print("\n" + "="*50)
    question = input("\nEnter your question: ")
    
    print(f"\nSearching for: '{question}'")
    results = search(question, chunks, vectors, k=config.TOP_K)
    
    print(f"\nTop {len(results)} results:\n")
    for i, result in enumerate(results):
        print(f"--- Result {i+1} (Page {result['page']}, Score: {result['score']:.3f}) ---")
        print(result['text'][:300] + "..." if len(result['text']) > 300 else result['text'])
        print()
