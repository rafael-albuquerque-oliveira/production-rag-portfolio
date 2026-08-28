from langfuse.decorators import observe
from typing import List, Dict, Any
from qdrant_client import QdrantClient
from qdrant_client.http import models
from sentence_transformers import CrossEncoder
from fastembed import TextEmbedding, SparseTextEmbedding
from src.config import settings


class HybridRetriever:
    def __init__(self, qdrant_client: QdrantClient):
        self.client = qdrant_client
        self.collection_name = settings.COLLECTION_NAME

        print("Loading Retriever Models explicitly...")
        self.dense_model = TextEmbedding(model_name=settings.DENSE_MODEL)
        self.sparse_model = SparseTextEmbedding(model_name=settings.SPARSE_MODEL)
        self.reranker = CrossEncoder(settings.RERANKER_MODEL, max_length=512)

    @observe(name="Retrieval_and_Reranking")
    def retrieve(
        self, query: str, initial_top_k: int = 10, final_top_k: int = 3
    ) -> List[Dict[str, Any]]:
        print(f"Executing explicit hybrid search for: '{query}'")

        # 1. Generate Query Embeddings explicitly
        query_dense = list(self.dense_model.embed([query]))[0].tolist()
        query_sparse_gen = list(self.sparse_model.embed([query]))[0]
        query_sparse = models.SparseVector(
            indices=query_sparse_gen.indices.tolist(),
            values=query_sparse_gen.values.tolist(),
        )

        # 2. Advanced Hybrid Search using Reciprocal Rank Fusion (RRF)
        prefetch = [
            models.Prefetch(query=query_dense, using="dense", limit=initial_top_k),
            models.Prefetch(query=query_sparse, using="sparse", limit=initial_top_k),
        ]

        search_results = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=prefetch,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=initial_top_k,
        ).points

        if not search_results:
            return []

        # 3. Extract payload for Reranking
        docs = [hit.payload["text"] for hit in search_results]
        metadatas = [
            {k: v for k, v in hit.payload.items() if k != "text"}
            for hit in search_results
        ]

        # 4. Cross-Encoder Reranking
        cross_input = [[query, doc] for doc in docs]
        cross_scores = self.reranker.predict(cross_input)

        scored_docs = list(zip(cross_scores, docs, metadatas))
        scored_docs.sort(key=lambda x: x[0], reverse=True)

        final_results = []
        for i, (score, doc, meta) in enumerate(scored_docs[:final_top_k]):
            final_results.append(
                {
                    "citation_id": f"[doc:{i+1}]",
                    "text": doc,
                    "metadata": meta,
                    "relevance_score": float(score),
                }
            )

        return final_results
