import os
from dotenv import load_dotenv

# Desativa o aviso de paralelismo do tokenizers no macOS/Linux
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Carrega as variáveis de ambiente
load_dotenv()


class Settings:
    """Project configuration settings."""

    # API Keys
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")

    # Qdrant Database Config
    COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "default_collection")

    # Models
    DENSE_MODEL = "BAAI/bge-small-en-v1.5"
    SPARSE_MODEL = "Qdrant/bm25"
    RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # ATUALIZADO: Usando o Qwen 27B, listado ativamente na sua conta
    LLM_MODEL = "qwen/qwen3.8-27b"


settings = Settings()
