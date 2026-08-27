from contextlib import asynccontextmanager
from typing import List
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from qdrant_client import QdrantClient

from src.indexer import DocumentIndexer
from src.retriever import HybridRetriever
from src.generator import RAGGenerator


# --- 1. Pydantic Schemas for Validation ---
class QueryRequest(BaseModel):
    query: str


class DocumentMetadata(BaseModel):
    citation_id: str
    relevance_score: float


class QueryResponse(BaseModel):
    answer: str
    sources: List[DocumentMetadata]


# --- 2. Global Application State ---
# In a real app, you'd use a dependency injection framework or request state
app_state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Startup event: Initializes the DB, Models, and indexes initial data.
    This runs exactly once before the API starts accepting requests.
    """
    print("--- Starting API and initializing ML Models ---")
    shared_client = QdrantClient(":memory:")

    # 1. Index sample data on startup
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

    indexer = DocumentIndexer(shared_client)
    indexer.build_collection(sample_docs, sample_meta)

    # 2. Store Retriever and Generator in global state
    app_state["retriever"] = HybridRetriever(shared_client)
    app_state["generator"] = RAGGenerator()

    print("--- API is ready to accept traffic ---")
    yield

    # Shutdown event
    print("--- Shutting down API ---")
    app_state.clear()


# --- 3. FastAPI Instance ---
app = FastAPI(
    title="Production RAG API",
    description="Hybrid RAG system with Cross-Encoder reranking and strict citations.",
    version="1.0.0",
    lifespan=lifespan,
)


# --- 4. API Endpoints ---
@app.post("/ask", response_model=QueryResponse)
async def ask_question(request: QueryRequest):
    """
    Main endpoint to process user queries using the Hybrid RAG engine.
    """
    try:
        retriever: HybridRetriever = app_state["retriever"]
        generator: RAGGenerator = app_state["generator"]

        # 1. Retrieve
        retrieved_docs = retriever.retrieve(request.query)

        # 2. Generate
        answer = generator.generate_answer(request.query, retrieved_docs)

        # 3. Format sources for the response
        sources = [
            DocumentMetadata(
                citation_id=doc["citation_id"], relevance_score=doc["relevance_score"]
            )
            for doc in retrieved_docs
        ]

        return QueryResponse(answer=answer, sources=sources)

    except Exception as e:
        # Prevent internal stack traces from leaking to the client
        raise HTTPException(status_code=500, detail=str(e))
