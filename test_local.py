from qdrant_client import QdrantClient
from src.indexer import DocumentIndexer
from src.retriever import HybridRetriever
from src.generator import RAGGenerator


def run_end_to_end_test():
    print("--- 1. System Initialization ---")
    # We create a SINGLE database instance and share it across modules (Dependency Injection)
    shared_qdrant_client = QdrantClient(":memory:")

    # Sample texts simulating corporate technical documentation
    sample_docs = [
        "The customer data pipeline runs on Databricks using PySpark. It is triggered every 6 hours by Apache Airflow.",
        "For predictive modeling, we use Vertex AI on GCP for distributed training of XGBoost models.",
        "The reimbursement policy for graduate courses or MBAs requires prior manager approval and has an annual limit of $5,000.",
    ]
    sample_meta = [
        {"source": "data_engineering_wiki.md"},
        {"source": "mlops_architecture.pdf"},
        {"source": "hr_policies.pdf"},
    ]

    print("\n--- 2. Indexing (Ingestion) ---")
    indexer = DocumentIndexer(shared_qdrant_client)
    indexer.build_collection(sample_docs, sample_meta)

    print("\n--- 3. Retrieval & Reranking ---")
    retriever = HybridRetriever(shared_qdrant_client)

    # The user's question
    user_query = (
        "Which tool orchestrates the Databricks pipeline and how often does it run?"
    )

    retrieved_docs = retriever.retrieve(user_query, initial_top_k=5, final_top_k=2)

    print("\nRetrieved Documents:")
    for doc in retrieved_docs:
        print(
            f"{doc['citation_id']} (Score: {doc['relevance_score']:.2f}) -> {doc['text'][:50]}..."
        )

    print("\n--- 4. Generation (LLM) ---")
    generator = RAGGenerator()
    final_answer = generator.generate_answer(user_query, retrieved_docs)

    print("\nFINAL ANSWER:")
    print(final_answer)


if __name__ == "__main__":
    run_end_to_end_test()
