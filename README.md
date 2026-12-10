# Enterprise Agentic RAG & Automated Evaluation System

An end-to-end, production-ready **Agentic Retrieval-Augmented Generation (RAG)** and **Text-to-SQL** pipeline built with **LangGraph**, **FastAPI**, **Qdrant**, and **Gemini**. Designed to dynamically route enterprise queries across unstructured PDF documents and structured SQL databases while enforcing strict citation and anti-hallucination guardrails.

---

## System Architecture

```mermaid
graph TD
    User[User Query / FastAPI] --> Router{LangGraph Query Router}
    Router -->|Unstructured PDFs| Hybrid[Hybrid Search: Qdrant Dense + BM25]
    Hybrid --> Rerank[LLM Listwise Re-ranker]
    Rerank --> Guard[Pydantic Citation & Grounding Guardrail]
    Router -->|Financial / Sales Metrics| SQL[Read-Only Text-to-SQL Agent]
    SQL --> Guard
    Router -->|Unrelated Query| Refuse[Out-of-Scope Guardrail]
    Guard --> Response[Grounded JSON Response + Citations]

enterprise-agentic-rag/
├── app/
│   ├── __init__.py
│   ├── config.py          # Environment & model configuration
│   ├── ingestion.py       # PDF chunking & Qdrant dense vector indexing
│   ├── retrieval.py       # Hybrid search (Dense + BM25 RRF) & re-ranking
│   ├── graph.py           # LangGraph router, RAG/SQL nodes & guardrails
│   └── main.py            # FastAPI REST endpoints (/ingest, /chat, /health)
├── data/
│   └── setup_data.py      # Sample SQLite revenue database generator
├── .dockerignore
├── .env.example
├── .gitignore
├── Dockerfile
├── requirements.txt
└── README.md