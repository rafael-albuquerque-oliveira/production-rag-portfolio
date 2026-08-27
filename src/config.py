import os
from dotenv import load_dotenv

# Load environment variables from .env file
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
    LLM_MODEL = "llama3-8b-8192"  # Groq's fast Llama 3 model


settings = Settings()
