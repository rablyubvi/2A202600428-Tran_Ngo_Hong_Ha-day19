from __future__ import annotations

import os
import json
from typing import List, Dict, Any

from ingestion.crawler import crawl_corpus
from ingestion.chunker import chunk_text
from ingestion.extractor import extract_triples

from graph.builder import build_graph_from_corpus, GraphBuilder

from retriever.graph_rag import GraphRAG
from retriever.flat_rag import flat_rag_pipeline

from evaluation.evaluator import RAGEvaluator

from app.config import vector_store


RUN_CRAWL = False
RUN_EXTRACT = False
RUN_BUILD_GRAPH = False
RUN_BUILD_VECTOR = False
RUN_EVAL = True


SEEDS = [
    "Google",
    "Microsoft",
    "Apple Inc.",
    "Amazon (company)"
]

MAX_PAGES = 10
GRAPH_DIR = "data/graph"
CORPUS_PATH = "data/raw/wiki_corpus.json"
PROCESSED_PATH = "data/processed.json"
DATASET_PATH = "evaluation/dataset.json"
REPORT_PATH = "evaluation/report.json"
VECTOR_DIR = "data/vector"


def step_crawl():
    corpus = crawl_corpus(SEEDS, max_pages=MAX_PAGES)
    print(f"Collected {len(corpus)} pages")
    return corpus


def step_extract(corpus: List[Dict[str, Any]]):
    processed = []

    for doc in corpus:
        chunks = chunk_text(doc["text"])

        all_triples = []
        for c in chunks:
            triples = extract_triples(c)
            all_triples.extend(triples)

        if len(all_triples) == 0:
            continue

        processed.append({
            "title": doc["title"],
            "triples": all_triples,
            "chunks": chunks,
        })

        print(f"{doc['title']}: {len(all_triples)} triples")

    return processed


def step_build_graph(processed):
    builder = build_graph_from_corpus(processed, embed=True)
    builder.save(GRAPH_DIR)
    print(f"Nodes: {len(builder.graph.G.nodes)}")
    print(f"Edges: {len(builder.graph.G.edges)}")
    return builder


def step_build_vector(processed):
    chunks = []
    for doc in processed:
        chunks.extend(doc["chunks"])

    vector_store.add(chunks)
    vector_store.save(VECTOR_DIR)

    print(f"Indexed {len(chunks)} chunks")


def build_pipelines(builder: GraphBuilder):
    graph_rag = GraphRAG(builder)

    def run_graph(query: str):
        return graph_rag.answer(query)

    def run_flat(query: str):
        return flat_rag_pipeline(query)

    return run_graph, run_flat


def step_evaluate(run_graph, run_flat):
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    evaluator = RAGEvaluator(run_graph, run_flat)
    report = evaluator.evaluate(dataset, save_path=REPORT_PATH)

    print(json.dumps(report["summary"], indent=2))
    return report


def save_json(path, data):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    os.makedirs("data", exist_ok=True)
    os.makedirs("data/raw", exist_ok=True)

    corpus = step_crawl()
    save_json(CORPUS_PATH, corpus)

    processed = step_extract(corpus)
    save_json(PROCESSED_PATH, processed)

    builder = step_build_graph(processed)

    step_build_vector(processed)

    run_graph, run_flat = build_pipelines(builder)

    step_evaluate(run_graph, run_flat)


if __name__ == "__main__":
    main()