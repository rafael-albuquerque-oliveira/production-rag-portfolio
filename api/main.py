from contextlib import asynccontextmanager
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from qdrant_client import QdrantClient
from langfuse.decorators import observe, langfuse_context
from langfuse import Langfuse

from src.indexer import DocumentIndexer
from src.retriever import HybridRetriever
from src.generator import RAGGenerator


# --- 1. Pydantic Schemas ---
class QueryRequest(BaseModel):
    query: str


class DocumentMetadata(BaseModel):
    citation_id: str
    relevance_score: float


class QueryResponse(BaseModel):
    answer: str
    sources: List[DocumentMetadata]
    trace_id: str = ""  # Força a existência do campo no JSON


class FeedbackRequest(BaseModel):
    trace_id: str
    score: int
    comment: Optional[str] = None


# --- 2. Global State ---
app_state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    app_state["langfuse"] = Langfuse()

    shared_client = QdrantClient(":memory:")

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

    app_state["retriever"] = HybridRetriever(shared_client)
    app_state["generator"] = RAGGenerator()
    yield

    app_state["langfuse"].flush()
    app_state.clear()


app = FastAPI(title="Production RAG API", lifespan=lifespan)


# --- 3. Endpoints ---
@app.post("/ask", response_model=QueryResponse)
@observe(name="RAG_Endpoint")
async def ask_question(request: QueryRequest):
    try:
        retriever: HybridRetriever = app_state["retriever"]
        generator: RAGGenerator = app_state["generator"]

        retrieved_docs = retriever.retrieve(request.query)
        answer = generator.generate_answer(request.query, retrieved_docs)

        sources = [
            DocumentMetadata(
                citation_id=doc["citation_id"], relevance_score=doc["relevance_score"]
            )
            for doc in retrieved_docs
        ]

        # Captura o ID do trace com segurança
        trace_id = langfuse_context.get_current_trace_id() or "trace_not_found"

        return QueryResponse(answer=answer, sources=sources, trace_id=trace_id)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/feedback")
async def submit_feedback(request: FeedbackRequest):
    lf: Langfuse = app_state["langfuse"]
    lf.score(
        trace_id=request.trace_id,
        name="user_feedback",
        value=request.score,
        comment=request.comment,
    )
    return {"status": "feedback recorded"}
