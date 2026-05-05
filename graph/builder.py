from __future__ import annotations
import os
import json
from typing import List, Dict, Any, Iterable, Optional
from collections import defaultdict
from openai import OpenAI
from graph.storage import GraphStore

Triple = Dict[str, str]  # {subject, predicate, object}

def _normalize_entity(x: str) -> str:
    """
    Chuẩn hoá tên entity để giảm duplicate node.
    """
    if not x:
        return ""
    x = x.strip()
    x = x.replace("Inc.", "").replace("Corporation", "").strip()
    return x


def _dedupe_triples(triples: Iterable[Triple]) -> List[Triple]:
    seen = set()
    out: List[Triple] = []
    for t in triples:
        s = _normalize_entity(t.get("subject", ""))
        p = t.get("predicate", "").strip()
        o = _normalize_entity(t.get("object", ""))
        if not s or not p or not o:
            continue
        key = (s, p, o)
        if key not in seen:
            seen.add(key)
            out.append({"subject": s, "predicate": p, "object": o})
    return out

class NodeEmbedder:
    """
    Tạo embedding cho từng node (NodeRAG).
    Mặc định dùng OpenAI embeddings; có thể thay bằng Gemini nếu cần.
    """

    def __init__(self, model: str = "text-embedding-3-small"):
        self.client = OpenAI()
        self.model = model

    def embed_text(self, text: str) -> List[float]:
        resp = self.client.embeddings.create(
            model=self.model,
            input=text
        )
        return resp.data[0].embedding

    def node_text(self, node: str, relations: List[str]) -> str:
        """
        Tạo 'description' cho node từ các quan hệ xung quanh.
        """
        rel_str = "; ".join(relations[:10])  # limit tránh quá dài
        return f"Entity: {node}. Relations: {rel_str}"

    def embed_node(self, node: str, relations: List[str]) -> List[float]:
        text = self.node_text(node, relations)
        return self.embed_text(text)
    
class GraphBuilder:
    def __init__(
        self,
        graph: Optional[GraphStore] = None,
        embedder: Optional[NodeEmbedder] = None,
    ):
        self.graph = graph or GraphStore()
        self.embedder = embedder or NodeEmbedder()

        self.node_embeddings: Dict[str, List[float]] = {}

        self.node_relations: Dict[str, List[str]] = defaultdict(list)
    def add_triples(self, triples: List[Triple]) -> None:
        triples = _dedupe_triples(triples)

        for t in triples:
            s = t["subject"]
            p = t["predicate"]
            o = t["object"]

            self.graph.add_edge(s, o, p)

            self.node_relations[s].append(f"{s} --{p}--> {o}")
            self.node_relations[o].append(f"{s} --{p}--> {o}")

    def add_triples_from_docs(self, docs: List[Dict[str, Any]]) -> None:
        """
        docs format:
        [
          {
            "title": "...",
            "triples": [...]
          }
        ]
        """
        for d in docs:
            triples = d.get("triples", [])
            self.add_triples(triples)


    def build_embeddings(self, nodes: Optional[List[str]] = None) -> None:
        """
        Tạo embedding cho tất cả nodes hoặc subset.
        """
        if nodes is None:
            nodes = list(self.graph.G.nodes)

        for node in nodes:
            rels = self.node_relations.get(node, [])
            emb = self.embedder.embed_node(node, rels)
            self.node_embeddings[node] = emb


    def find_similar_nodes(self, query: str, top_k: int = 3) -> List[str]:
        """
        Dùng embedding node để tìm seed nodes từ query.
        """
        if not self.node_embeddings:
            return []

        q_emb = self.embedder.embed_text(query)

        import numpy as np

        def cosine(a, b):
            a = np.array(a)
            b = np.array(b)
            return (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)

        scores = []
        for node, emb in self.node_embeddings.items():
            score = cosine(q_emb, emb)
            scores.append((score, node))

        scores.sort(reverse=True)
        return [n for _, n in scores[:top_k]]


    def save(self, dir_path: str) -> None:
        os.makedirs(dir_path, exist_ok=True)

        self.graph.save(os.path.join(dir_path, "graph.pkl"))

        with open(os.path.join(dir_path, "node_embeddings.json"), "w") as f:
            json.dump(self.node_embeddings, f)

    def load(self, dir_path: str) -> None:
        self.graph.load(os.path.join(dir_path, "graph.pkl"))

        with open(os.path.join(dir_path, "node_embeddings.json"), "r") as f:
            self.node_embeddings = json.load(f)
def build_graph_from_corpus(
    corpus: List[Dict[str, Any]],
    embed: bool = True,
) -> GraphBuilder:
    """
    corpus format:
    [
      {
        "title": "...",
        "triples": [...]
      }
    ]
    """
    builder = GraphBuilder()
    builder.add_triples_from_docs(corpus)

    if embed:
        builder.build_embeddings()

    return builder


if __name__ == "__main__":
    corpus = [
        {
            "title": "Google",
            "triples": [
                {"subject": "Google", "predicate": "FOUNDED_BY", "object": "Larry Page"},
                {"subject": "Google", "predicate": "ACQUIRED", "object": "YouTube"},
            ],
        }
    ]

    builder = build_graph_from_corpus(corpus)

    print("Nodes:", list(builder.graph.G.nodes))
    print("Edges:", list(builder.graph.G.edges(data=True)))

    print("\nSimilar to query:")
    print(builder.find_similar_nodes("Who founded YouTube company?"))