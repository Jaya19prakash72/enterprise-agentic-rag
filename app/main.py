import os
import shutil
from typing import List
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from app.ingestion import ingest_pdf
from app.graph import agent_app

app = FastAPI(
    title="Enterprise Agentic RAG API",
    description="Multi-agent LangGraph RAG & Text-to-SQL system with Hybrid Search and Guardrails",
    version="1.0.0",
)

class ChatRequest(BaseModel):
    question: str

class ChatResponse(BaseModel):
    route_used: str
    answer: str
    citations: List[str]
    is_grounded: bool

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.post("/ingest")
async def ingest_document(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    os.makedirs("data/uploads", exist_ok=True)
    file_path = f"data/uploads/{file.filename}"
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    chunks_indexed = ingest_pdf(file_path)
    return {"filename": file.filename, "chunks_indexed": chunks_indexed}

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    result = agent_app.invoke({"question": request.question})
    return ChatResponse(
        route_used=result.get("route", "unknown"),
        answer=result.get("answer", ""),
        citations=result.get("citations", []),
        is_grounded=result.get("is_grounded", False),
    )

# Serve frontend pages at "/" and "/architecture.html" (must stay at the bottom)
app.mount("/", StaticFiles(directory="static", html=True), name="static")