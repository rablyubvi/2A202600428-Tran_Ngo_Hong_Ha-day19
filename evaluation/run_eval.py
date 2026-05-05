import json
from evaluation.evaluator import RAGEvaluator

from app.graph import graph
from retriever.flat_rag import flat_rag_pipeline  # bạn cần viết wrapper này
from retriever.graph_rag import GraphRAG
from graph.builder import GraphBuilder

builder = GraphBuilder()
builder.load("data/graph")

graph_rag = GraphRAG(builder)


def run_graph(query: str):
    return graph_rag.answer(query)

def run_flat(query: str):
    return flat_rag_pipeline(query)

with open("evaluation/dataset.json", "r", encoding="utf-8") as f:
    dataset = json.load(f)


evaluator = RAGEvaluator(run_graph, run_flat)

report = evaluator.evaluate(
    dataset,
    save_path="evaluation/report.json"
)

print("\n=== SUMMARY ===")
print(json.dumps(report["summary"], indent=2))