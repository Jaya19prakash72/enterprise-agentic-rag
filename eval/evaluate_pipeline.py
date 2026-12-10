import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from app.config import settings
from app.graph import agent_app

judge_llm = ChatGoogleGenerativeAI(
    model=settings.llm_model,
    google_api_key=settings.google_api_key,
)

class EvalScore(BaseModel):
    faithfulness: float = Field(description="Score 0.0 to 1.0: Is the answer strictly supported by retrieved_contexts?")
    answer_relevancy: float = Field(description="Score 0.0 to 1.0: Does the answer directly and completely answer the question?")

test_cases = [
    {"question": "What was the Q2-2026 revenue for AI Cloud Suite in APAC?", "expected_route": "sql_query"},
    {"question": "Which region had the highest revenue in Q2-2026?", "expected_route": "sql_query"},
    {"question": "Compare Q1-2026 and Q2-2026 revenue in APAC.", "expected_route": "sql_query"},
    {"question": "What is the weather forecast for tomorrow?", "expected_route": "out_of_scope"},
]

structured_judge = judge_llm.with_structured_output(EvalScore)
total_faithfulness, total_relevancy, correct_routes = 0.0, 0.0, 0

for case in test_cases:
    res = agent_app.invoke({"question": case["question"]})
    if res["route"] == case["expected_route"]:
        correct_routes += 1

    score = structured_judge.invoke(
        f"Evaluate this RAG/Agent response.\n"
        f"Question: {case['question']}\n"
        f"Retrieved Contexts: {res['retrieved_contexts']}\n"
        f"Generated Answer: {res['answer']}"
    )
    total_faithfulness += score.faithfulness
    total_relevancy += score.answer_relevancy
    print(f"Q: {case['question']} | Route: {res['route']} | Faithfulness: {score.faithfulness:.2f} | Relevancy: {score.answer_relevancy:.2f}")

n = len(test_cases)
print("\n=== BENCHMARK SUMMARY ===")
print(f"Routing Accuracy : {correct_routes}/{n} ({(correct_routes/n)*100:.1f}%)")
print(f"Avg Faithfulness : {total_faithfulness/n:.2f}")
print(f"Avg Relevancy    : {total_relevancy/n:.2f}")