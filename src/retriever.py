from typing import List, Dict, Any
from qdrant_client import QdrantClient
from sentence_transformers import CrossEncoder
from src.config import settings


class HybridRetriever:
    def __init__(self, qdrant_client: QdrantClient):
        # We receive the client via dependency injection
        self.client = qdrant_client
        self.collection_name = settings.COLLECTION_NAME

        print("Loading Reranker model (this might take a few seconds on first run)...")
        # The Cross-Encoder evaluates query-document pairs and scores them
        self.reranker = CrossEncoder(settings.RERANKER_MODEL, max_length=512)

    def retrieve(
        self, query: str, initial_top_k: int = 10, final_top_k: int = 3
    ) -> List[Dict[str, Any]]:
        """
        Executes a hybrid search in Qdrant, then re-ranks the results using a Cross-Encoder.
        """
        print(f"Executing hybrid search for: '{query}'")

        # 1. Hybrid Search (Dense + Sparse)
        # We fetch more documents than we need (initial_top_k) for the reranker to evaluate
        search_results = self.client.query(
            collection_name=self.collection_name, query_text=query, limit=initial_top_k
        )

        if not search_results:
            return []

        # Extract text and metadata from the Qdrant results
        docs = [hit.document for hit in search_results]
        metadatas = [hit.metadata for hit in search_results]

        # 2. Prepare pairs for the Cross-Encoder
        # Format required by sentence-transformers: [ [query, doc1], [query, doc2], ... ]
        cross_input = [[query, doc] for doc in docs]

        # 3. Reranking
        # This gives a highly accurate relevance score between the query and each document
        cross_scores = self.reranker.predict(cross_input)

        # 4. Sort by the new scores and select the best ones
        scored_docs = list(zip(cross_scores, docs, metadatas))
        scored_docs.sort(key=lambda x: x[0], reverse=True)

        # 5. Format the output and inject a 'citation_id' for grounding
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
