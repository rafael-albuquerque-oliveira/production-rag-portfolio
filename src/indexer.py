import uuid
from typing import List, Dict, Any
from qdrant_client import QdrantClient
from qdrant_client.http import models
from fastembed import TextEmbedding, SparseTextEmbedding
from src.config import settings


class DocumentIndexer:
    def __init__(self, qdrant_client: QdrantClient):
        self.client = qdrant_client
        self.collection_name = settings.COLLECTION_NAME

        print("Loading Embedding Models explicitly (bypassing abstractions)...")
        # Instantiate FastEmbed directly
        self.dense_model = TextEmbedding(model_name=settings.DENSE_MODEL)
        self.sparse_model = SparseTextEmbedding(model_name=settings.SPARSE_MODEL)

    def naive_chunker(self, text: str, chunk_size: int = 500) -> List[str]:
        words = text.split()
        chunks = []
        for i in range(0, len(words), chunk_size):
            chunk = " ".join(words[i : i + chunk_size])
            chunks.append(chunk)
        return chunks

    def build_collection(self, texts: List[str], metadatas: List[Dict[str, Any]]):
        print(f"Creating explicit collection: {self.collection_name}")

        # Explicitly define vector configurations for Hybrid Search
        self.client.recreate_collection(
            collection_name=self.collection_name,
            vectors_config={
                "dense": models.VectorParams(size=384, distance=models.Distance.COSINE)
            },
            sparse_vectors_config={"sparse": models.SparseVectorParams()},
        )

        all_chunks = []
        all_metadatas = []

        for text, meta in zip(texts, metadatas):
            chunks = self.naive_chunker(text)
            for chunk in chunks:
                all_chunks.append(chunk)
                all_metadatas.append(meta)

        print(f"Generating vectors for {len(all_chunks)} chunks...")
        # Generate raw embeddings
        dense_embeddings = list(self.dense_model.embed(all_chunks))
        sparse_embeddings = list(self.sparse_model.embed(all_chunks))

        ids = [uuid.uuid4().hex for _ in all_chunks]
        points = []

        # Build the payload point by point
        for i, chunk in enumerate(all_chunks):
            sparse_vector = models.SparseVector(
                indices=sparse_embeddings[i].indices.tolist(),
                values=sparse_embeddings[i].values.tolist(),
            )

            points.append(
                models.PointStruct(
                    id=ids[i],
                    vector={
                        "dense": dense_embeddings[i].tolist(),
                        "sparse": sparse_vector,
                    },
                    payload={"text": chunk, **all_metadatas[i]},
                )
            )

        print("Uploading explicit points to Qdrant...")
        self.client.upsert(collection_name=self.collection_name, points=points)
        print("Upload complete!")
