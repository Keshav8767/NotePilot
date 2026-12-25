"""Evaluation script for retrieval performance."""

import pandas as pd
import matplotlib.pyplot as plt
from pdf_utils import extract_pages, clean_text
from retriever import embed_chunks, search
import config
import numpy as np


def chunk_pages_with_size(pages, chunk_size, overlap):
    """
    Create chunks with custom size (similar to chunk_pages but parameterized).
    
    Args:
        pages: List of page dicts
        chunk_size: Words per chunk
        overlap: Words overlap between chunks
        
    Returns:
        List of chunk dicts
    """
    chunks = []
    
    for page_data in pages:
        page_num = page_data['page']
        text = clean_text(page_data['text'])
        words = text.split()
        
        if len(words) <= chunk_size:
            chunks.append({
                'page': page_num,
                'text': text
            })
            continue
        
        start = 0
        while start < len(words):
            end = start + chunk_size
            chunk_words = words[start:end]
            
            chunks.append({
                'page': page_num,
                'text': ' '.join(chunk_words)
            })
            
            start += chunk_size - overlap
            
            if end >= len(words):
                break
    
    return chunks


def evaluate_chunk_size(pages, test_df, chunk_size):
    """
    Evaluate retrieval performance for a given chunk size.
    
    Args:
        pages: Extracted PDF pages
        test_df: DataFrame with 'question' and 'expected_page' columns
        chunk_size: Words per chunk
        
    Returns:
        Dict with metrics
    """
    print(f"\nEvaluating chunk size: {chunk_size} words")
    print("-" * 50)
    
    # Create chunks
    chunks = chunk_pages_with_size(pages, chunk_size, config.CHUNK_OVERLAP)
    print(f"Created {len(chunks)} chunks")
    
    # Embed chunks
    print("Embedding chunks...")
    vectors = embed_chunks(chunks)
    
    # Evaluate each question
    top1_hits = 0
    top3_hits = 0
    
    for idx, row in test_df.iterrows():
        question = row['question']
        expected_page = int(row['expected_page'])
        
        # Search
        results = search(question, chunks, vectors, k=3)
        
        # Check if expected page is in top 1
        if results[0]['page'] == expected_page:
            top1_hits += 1
        
        # Check if expected page is in top 3
        top3_pages = [r['page'] for r in results]
        if expected_page in top3_pages:
            top3_hits += 1
        
        print(f"Q{idx+1}: Expected page {expected_page}, Got top-3 pages {top3_pages}")
    
    total = len(test_df)
    
    metrics = {
        'chunk_size': chunk_size,
        'num_chunks': len(chunks),
        'top1_accuracy': top1_hits / total,
        'top3_accuracy': top3_hits / total,
        'top1_hits': top1_hits,
        'top3_hits': top3_hits,
        'total_questions': total
    }
    
    print(f"\nResults:")
    print(f"  Top-1 Accuracy: {metrics['top1_accuracy']:.2%} ({top1_hits}/{total})")
    print(f"  Top-3 Accuracy: {metrics['top3_accuracy']:.2%} ({top3_hits}/{total})")
    
    return metrics


def main():
    print("NotePilot Evaluation")
    print("=" * 50)
    
    # Load test questions
    print("\nLoading test questions from test_questions.csv...")
    test_df = pd.read_csv("test_questions.csv")
    print(f"Loaded {len(test_df)} test questions")
    
    # Load PDF
    print("\nLoading PDF from data/notes.pdf...")
    pages = extract_pages("data/notes.pdf")
    print(f"Extracted {len(pages)} pages")
    
    # Test different chunk sizes
    chunk_sizes = [100, 150, 250]
    results = []
    
    for chunk_size in chunk_sizes:
        metrics = evaluate_chunk_size(pages, test_df, chunk_size)
        results.append(metrics)
    
    # Create results DataFrame
    results_df = pd.DataFrame(results)
    
    # Save results
    print("\n" + "=" * 50)
    print("Saving results to results.csv...")
    results_df.to_csv("results.csv", index=False)
    print("✓ Saved results.csv")
    
    # Display results table
    print("\nFinal Results:")
    print(results_df.to_string(index=False))
    
    # Create visualization
    print("\nCreating visualization...")
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x = np.arange(len(chunk_sizes))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, results_df['top1_accuracy'] * 100, width, 
                   label='Top-1 Accuracy', color='#2E86AB')
    bars2 = ax.bar(x + width/2, results_df['top3_accuracy'] * 100, width,
                   label='Top-3 Accuracy', color='#A23B72')
    
    ax.set_xlabel('Chunk Size (words)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    ax.set_title('NotePilot Retrieval Performance by Chunk Size', 
                 fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(chunk_sizes)
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_ylim(0, 105)
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.1f}%',
                   ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('results.png', dpi=300, bbox_inches='tight')
    print("✓ Saved results.png")
    
    print("\nEvaluation complete!")


if __name__ == "__main__":
    main()
