import uuid
from typing import List, Dict, Any
from qdrant_client import QdrantClient
from src.config import settings


class DocumentIndexer:
    def __init__(self, qdrant_client: QdrantClient):
        # Initializing local Qdrant in-memory for the portfolio
        # In production, this would be a URL and API Key pointing to a server
        self.client = QdrantClient(":memory:")
        self.collection_name = settings.COLLECTION_NAME

        # Configure FastEmbed models (downloads automatically on first run)
        self.client.set_model(settings.DENSE_MODEL)
        self.client.set_sparse_model(settings.SPARSE_MODEL)

    def naive_chunker(self, text: str, chunk_size: int = 500) -> List[str]:
        """
        A very basic function to split text into chunks.
        In production, use semantic chunking or tools like 'unstructured'.
        """
        words = text.split()
        chunks = []
        for i in range(0, len(words), chunk_size):
            chunk = " ".join(words[i : i + chunk_size])
            chunks.append(chunk)
        return chunks

    def build_collection(self, texts: List[str], metadatas: List[Dict[str, Any]]):
        """
        Processes texts, chunks them, and uploads to Qdrant with hybrid indexing.
        """
        print(f"Creating collection: {self.collection_name}")

        self.client.recreate_collection(
            collection_name=self.collection_name,
            vectors_config=self.client.get_fastembed_vector_params(),
            sparse_vectors_config=self.client.get_fastembed_sparse_vector_params(),
        )

        all_chunks = []
        all_metadatas = []

        # Process each document
        for text, meta in zip(texts, metadatas):
            chunks = self.naive_chunker(text)
            for chunk in chunks:
                all_chunks.append(chunk)
                all_metadatas.append(meta)

        # Generate unique IDs for each chunk
        ids = [uuid.uuid4().hex for _ in all_chunks]

        print(f"Uploading {len(all_chunks)} chunks to Qdrant...")

        # The 'add' method automatically generates dense and sparse vectors via FastEmbed
        self.client.add(
            collection_name=self.collection_name,
            documents=all_chunks,
            metadata=all_metadatas,
            ids=ids,
        )

        print("Upload complete!")


# --- Quick Test Block ---
if __name__ == "__main__":
    sample_docs = [
        "The new hybrid engine XYZ-99 increases fuel efficiency by 20%.",
        "Quarterly revenue for Q3 2023 was $4.5 million, missing the target.",
    ]
    sample_meta = [
        {"source": "engineering_manual_v2.pdf"},
        {"source": "q3_financial_report.pdf"},
    ]

    indexer = DocumentIndexer()
    indexer.build_collection(sample_docs, sample_meta)
