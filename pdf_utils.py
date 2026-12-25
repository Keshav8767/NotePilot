"""PDF reading and text processing utilities."""

import re
from pypdf import PdfReader
import config


def extract_pages(pdf_file):
    """
    Extract text from PDF, one page at a time.
    
    Args:
        pdf_file: Path to PDF file or file-like object
        
    Returns:
        List of dicts with 'page' (1-indexed) and 'text' keys
    """
    reader = PdfReader(pdf_file)
    pages = []
    
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        # Skip empty pages
        if text and text.strip():
            pages.append({
                'page': i + 1,
                'text': text
            })
    
    return pages


def clean_text(text):
    """
    Clean extracted text by rejoining hyphenated words and tidying whitespace.
    
    Args:
        text: Raw text string
        
    Returns:
        Cleaned text string
    """
    # Rejoin words split by hyphens at line ends
    text = re.sub(r'-\s*\n\s*', '', text)
    
    # Replace multiple whitespace (including newlines) with single space
    text = re.sub(r'\s+', ' ', text)
    
    # Trim leading and trailing whitespace
    text = text.strip()
    
    return text


def chunk_pages(pages):
    """
    Split pages into overlapping chunks. Chunks never cross page boundaries.
    
    Args:
        pages: List of dicts with 'page' and 'text' keys
        
    Returns:
        List of dicts with 'page' and 'text' keys (one chunk per dict)
    """
    chunks = []
    
    for page_data in pages:
        page_num = page_data['page']
        text = clean_text(page_data['text'])
        
        # Split into words
        words = text.split()
        
        # If page is shorter than chunk size, keep as single chunk
        if len(words) <= config.CHUNK_SIZE:
            chunks.append({
                'page': page_num,
                'text': text
            })
            continue
        
        # Create overlapping chunks from this page
        start = 0
        while start < len(words):
            end = start + config.CHUNK_SIZE
            chunk_words = words[start:end]
            
            chunks.append({
                'page': page_num,
                'text': ' '.join(chunk_words)
            })
            
            # Move forward by (chunk_size - overlap)
            start += config.CHUNK_SIZE - config.CHUNK_OVERLAP
            
            # Stop if we've covered all words
            if end >= len(words):
                break
    
    return chunks


if __name__ == "__main__":
    # Test with data/notes.pdf
    pdf_path = "data/notes.pdf"
    
    print(f"Reading {pdf_path}...")
    pages = extract_pages(pdf_path)
    print(f"Extracted {len(pages)} non-empty pages")
    
    print("\nChunking pages...")
    chunks = chunk_pages(pages)
    print(f"Created {len(chunks)} chunks")
    
    print("\nFirst 3 chunks:")
    for i, chunk in enumerate(chunks[:3]):
        print(f"\n--- Chunk {i+1} (Page {chunk['page']}) ---")
        print(chunk['text'][:200] + "..." if len(chunk['text']) > 200 else chunk['text'])
