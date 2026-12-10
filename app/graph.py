import sqlite3
from typing import TypedDict, Literal, List, Dict, Any
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END
from app.config import settings
from app.retrieval import hybrid_search_and_rerank

llm = ChatGoogleGenerativeAI(
    model=settings.llm_model,
    google_api_key=settings.google_api_key,
    temperature=0.0,
)

# --- 1. Pydantic Schemas for Structured Outputs & Guardrails ---

class RouteDecision(BaseModel):
    route: Literal["vector_search", "sql_query", "out_of_scope"] = Field(
        description=(
            "Choose 'sql_query' for questions about quarterly revenue, sales figures, "
            "regions, or product line financial metrics. "
            "Choose 'vector_search' for company policies, technical docs, or general knowledge in PDFs. "
            "Choose 'out_of_scope' for unrelated chit-chat, weather, or unsafe requests."
        )
    )
    reasoning: str = Field(description="Brief explanation for the routing choice.")

class SQLGeneration(BaseModel):
    sql_query: str = Field(
        description="A valid, read-only SQLite SELECT query for the quarterly_revenue table."
    )

class GroundedResponse(BaseModel):
    answer: str = Field(description="Comprehensive answer strictly derived from the provided context.")
    citations: List[str] = Field(
        description="List of exact sources used, e.g. ['sample_policy.pdf (Page 2)'] or ['company_sales.db']."
    )
    is_grounded: bool = Field(
        description="True ONLY if every claim in the answer is directly supported by the retrieved context."
    )

# --- 2. LangGraph State Definition ---

class AgentState(TypedDict):
    question: str
    route: str
    retrieved_contexts: List[str]
    citations: List[str]
    answer: str
    is_grounded: bool

# --- 3. Graph Nodes ---

def router_node(state: AgentState) -> Dict[str, Any]:
    structured_router = llm.with_structured_output(RouteDecision)
    decision = structured_router.invoke(
        f"Classify the following user question into the right data source:\n\nQuestion: {state['question']}"
    )
    return {"route": decision.route}

def vector_rag_node(state: AgentState) -> Dict[str, Any]:
    chunks = hybrid_search_and_rerank(state["question"], initial_k=8, top_n=3)
    if not chunks:
        return {
            "retrieved_contexts": [],
            "citations": [],
            "answer": "I could not find any relevant documents to answer your question.",
            "is_grounded": False,
        }

    contexts = [c["text"] for c in chunks]
    formatted_context = "\n\n---\n\n".join(
        [f"| Page {c['page']}]\n{c['text']}" for c in chunks]
    )

    structured_llm = llm.with_structured_output(GroundedResponse)
    prompt = (
        "You are a strict enterprise AI assistant. Answer the user's question using ONLY the context below.\n"
        "If the context does not contain the answer, set is_grounded=False and state that you don't know.\n\n"
        f"CONTEXT:\n{formatted_context}\n\n"
        f"QUESTION: {state['question']}"
    )
    result = structured_llm.invoke(prompt)

    return {
        "retrieved_contexts": contexts,
        "citations": result.citations,
        "answer": result.answer,
        "is_grounded": result.is_grounded,
    }

def sql_agent_node(state: AgentState) -> Dict[str, Any]:
    schema_info = (
        "Table: quarterly_revenue\n"
        "Columns: id (INT), quarter (TEXT, e.g. 'Q1-2026'), region (TEXT, e.g. 'APAC', 'EMEA', 'NA'), "
        "product_line (TEXT), revenue_usd (REAL), growth_pct (REAL)"
    )
    sql_llm = llm.with_structured_output(SQLGeneration)
    generated = sql_llm.invoke(
        f"Write a read-only SQLite SELECT query to answer the user's question.\n{schema_info}\n\nQuestion: {state['question']}"
    )

    query = generated.sql_query.strip()
    if not query.upper().startswith("SELECT"):
        return {
            "retrieved_contexts": [],
            "citations": [],
            "answer": "Guardrail Blocked: Only read-only SELECT queries are permitted.",
            "is_grounded": False,
        }

    try:
        conn = sqlite3.connect("data/company_sales.db")
        cursor = conn.cursor()
        cursor.execute(query)
        rows = cursor.fetchall()
        columns = [desc[0] for desc in cursor.description]
        conn.close()

        db_result = f"Executed SQL: {query}\nColumns: {columns}\nRows: {rows}"
        structured_llm = llm.with_structured_output(GroundedResponse)
        final = structured_llm.invoke(
            f"Summarize this SQL database result clearly to answer the question.\n\n{db_result}\n\nQuestion: {state['question']}"
        )
        return {
            "retrieved_contexts": [db_result],
            "citations": ["company_sales.db (quarterly_revenue)"],
            "answer": final.answer,
            "is_grounded": final.is_grounded,
        }
    except Exception as e:
        return {
            "retrieved_contexts": [],
            "citations": [],
            "answer": f"SQL Execution Error: {str(e)}",
            "is_grounded": False,
        }

def out_of_scope_node(state: AgentState) -> Dict[str, Any]:
    return {
        "retrieved_contexts": [],
        "citations": [],
        "answer": (
            "I am an Enterprise AI Assistant restricted to answering questions about internal company "
            "documents and quarterly revenue analytics. Your request falls outside my scope."
        ),
        "is_grounded": True,
    }

# --- 4. Compile StateGraph ---

def route_condition(state: AgentState) -> str:
    return state["route"]

workflow = StateGraph(AgentState)
workflow.add_node("router", router_node)
workflow.add_node("vector_search", vector_rag_node)
workflow.add_node("sql_query", sql_agent_node)
workflow.add_node("out_of_scope", out_of_scope_node)

workflow.set_entry_point("router")
workflow.add_conditional_edges(
    "router",
    route_condition,
    {
        "vector_search": "vector_search",
        "sql_query": "sql_query",
        "out_of_scope": "out_of_scope",
    },
)
workflow.add_edge("vector_search", END)
workflow.add_edge("sql_query", END)
workflow.add_edge("out_of_scope", END)

agent_app = workflow.compile()