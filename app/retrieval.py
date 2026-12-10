from typing import List, Dict, Any
from rank_bm25 import BM25Okapi
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from app.config import settings
from app.ingestion import client, embeddings

reranker_llm = ChatGoogleGenerativeAI(
    model=settings.llm_model,
    google_api_key=settings.google_api_key,
    temperature=0.0,
)

class RerankScores(BaseModel):
    scores: List[float] = Field(
        description="Relevance scores from 0.0 to 1.0 for each candidate passage in order."
    )

def hybrid_search_and_rerank(query: str, initial_k: int = 8, top_n: int = 3) -> List[Dict[str, Any]]:
    """
    1. Retrieves dense semantic matches from Qdrant.
    2. Scores all stored chunks with BM25 keyword matching.
    3. Merges both rankings via Reciprocal Rank Fusion (RRF).
    4. Re-ranks the top candidates using Gemini structured scoring.
    """
    if not client.collection_exists(settings.collection_name):
        return []

    # 1. Dense semantic retrieval from Qdrant
    query_vector = embeddings.embed_query(query)
    dense_hits = client.query_points(
        collection_name=settings.collection_name,
        query=query_vector,
        limit=initial_k,
    ).points

    # Fetch stored points for BM25 keyword matching
    all_points, _ = client.scroll(
        collection_name=settings.collection_name,
        limit=500,
        with_payload=True,
    )
    if not all_points:
        return []

    # 2. Sparse BM25 keyword scoring
    corpus = [p.payload["text"].lower().split() for p in all_points]
    bm25 = BM25Okapi(corpus)
    bm25_scores = bm25.get_scores(query.lower().split())

    bm25_ranked = sorted(
        zip(all_points, bm25_scores),
        key=lambda x: x[1],
        reverse=True,
    )[:initial_k]

    # 3. Reciprocal Rank Fusion (RRF)
    rrf_k = 60
    fused: Dict[str, Dict[str, Any]] = {}

    for rank, point in enumerate(dense_hits):
        pid = str(point.id)
        fused[pid] = {
            "payload": point.payload,
            "rrf_score": 1.0 / (rrf_k + rank + 1),
        }

    for rank, (point, _) in enumerate(bm25_ranked):
        pid = str(point.id)
        if pid not in fused:
            fused[pid] = {"payload": point.payload, "rrf_score": 0.0}
        fused[pid]["rrf_score"] += 1.0 / (rrf_k + rank + 1)

    top_candidates = [
        item["payload"]
        for item in sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)[:initial_k]
    ]

    if not top_candidates:
        return []

    # 4. Precision Re-ranking
    passages_block = "\n\n".join(
        [f"[{i}] {c['text']}" for i, c in enumerate(top_candidates)]
    )
    structured_reranker = reranker_llm.with_structured_output(RerankScores)
    rerank_result = structured_reranker.invoke(
        f"Score how directly each passage answers the query (0.0 = irrelevant, 1.0 = exact answer).\n"
        f"Return exactly {len(top_candidates)} floats.\n\n"
        f"Query: {query}\n\nPassages:\n{passages_block}"
    )

    for candidate, score in zip(top_candidates, rerank_result.scores):
        candidate["rerank_score"] = float(score)

    reranked = sorted(top_candidates, key=lambda x: x["rerank_score"], reverse=True)
    return reranked[:top_n]