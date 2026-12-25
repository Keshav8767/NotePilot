# NotePilot Configuration

# Ollama models
EMBEDDING_MODEL = "nomic-embed-text"
LLM_MODEL = "gemma4:e2b-it-qat"

# Ollama API
OLLAMA_BASE_URL = "http://localhost:11434"

# Chunking settings
CHUNK_SIZE = 100  # words per chunk
CHUNK_OVERLAP = 30  # words overlap between chunks

# Retrieval settings
TOP_K = 3  # number of chunks to retrieve
SIMILARITY_THRESHOLD = 0.3  # minimum similarity score to consider relevant
