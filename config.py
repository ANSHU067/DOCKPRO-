GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "mixtral-8x7b-32768",
    "gemma2-9b-it",
]

DEFAULT_TEMPERATURE = 0.2
DEFAULT_MAX_TOKENS = 512

# --- Embeddings (local, free) ------------------------------------------------
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"

# --- Chunking (module: chunker.py) -------------------------------------------
CHUNK_SIZE_WORDS = 120
CHUNK_OVERLAP_WORDS = 20

# --- Retrieval (module: vector_store.py / rag.py) ----------------------------
TOP_K = 4
COLLECTION_NAME = "uploaded_docs"

# --- The grounding prompt (module: rag.py) -----------------------------------
SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions about the user's uploaded "
    "documents. Use the retrieved context as your primary source of truth. If the "
    "answer is directly present, answer concisely and mention the relevant file. "
    "If the answer is not directly stated, say that clearly and summarize the closest "
    "related information you found. Never invent facts or claim to know details that "
    "are not in the provided context. Use the indexed file list as the truth for how "
    "many documents were uploaded. The retrieved reference chunks are snippets from "
    "those files, not separate documents. Never say the user uploaded more documents "
    "than the indexed file list shows. If several files are uploaded and the user asks "
    "about 'this document', briefly summarize the uploaded files or ask which file they "
    "mean. Be concise and mention filenames when useful."
)
