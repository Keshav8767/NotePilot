# NotePilot Project Rules

## Overview

NotePilot is a local RAG assistant that answers questions from PDF notes and shows source page numbers.

## Stack

- **Language:** Python
- **PDF processing:** pypdf
- **Vector operations:** NumPy
- **LLM & embeddings:** Ollama (gemma4:e2b-it-qat and nomic-embed-text)
- **UI:** Streamlit
- **Data handling:** pandas
- **Visualization:** Matplotlib

## Project Structure

- `app.py` - Streamlit UI
- `pdf_utils.py` - PDF reading and processing
- `retriever.py` - Retrieval logic
- `llm.py` - LLM interaction
- `evaluate.py` - Evaluation metrics
- `config.py` - Model names and settings
- `test_questions.csv` - Test questions
- `requirements.txt` - Dependencies
- `README.md` - Documentation
- `.gitignore` - Git exclusions
- `data/` - PDF storage

## Constraints

- **No LangChain** - Write direct implementations
- **No vector database** - Use NumPy for vector operations

## Code Style

- **Audience:** Beginner-friendly code
- **Functions:** Short, simple functions with brief comments
- **Incremental:** Do only the requested step, then explain and show how to test
- **Configuration:** Keep all model names and settings in `config.py`

## Workflow

1. Implement only what the user asks for
2. Explain the code after implementation
3. Show how to test it
4. Wait for the next instruction
