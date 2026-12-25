# NotePilot Configuration

# Ollama models
EMBEDDING_MODEL = "nomic-embed-text"
LLM_MODEL = "gemma2:2b-it-q4_K_M"

# Ollama API
OLLAMA_BASE_URL = "http://localhost:11434"

# Chunking settings
CHUNK_SIZE = 150  # words per chunk
CHUNK_OVERLAP = 30  # words overlap between chunks

# Retrieval settings
TOP_K = 3  # number of chunks to retrieve
