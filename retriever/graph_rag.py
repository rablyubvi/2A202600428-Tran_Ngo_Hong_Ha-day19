from __future__ import annotations

import os
from typing import List, Dict, Any
from openai import OpenAI

from graph.builder import GraphBuilder

from dotenv import load_dotenv
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
client = OpenAI()

SYSTEM_PROMPT = """
You are a reasoning assistant.

Use ONLY the provided graph context to answer the question.
If the answer cannot be inferred, say "I don't know".

Be precise and concise.
"""


def build_prompt(query: str, context: str) -> str:
    return f"""
Graph Context:
{context}

Question:
{query}

Answer:
"""
def bfs_paths(graph, start_nodes: List[str], max_depth: int = 2) -> List[List[str]]:
    """
    BFS traversal lấy paths trong graph
    """
    paths = []

    for start in start_nodes:
        queue = [(start, [start])]

        while queue:
            node, path = queue.pop(0)

            if len(path) > max_depth:
                continue

            neighbors = list(graph.G.neighbors(node))

            for n in neighbors:
                if n in path:
                    continue

                new_path = path + [n]
                paths.append(new_path)
                queue.append((n, new_path))

    return paths


def paths_to_text(graph, paths: List[List[str]]) -> str:
    """
    Convert graph paths → text triples
    """
    lines = []

    for path in paths:
        for i in range(len(path) - 1):
            s = path[i]
            o = path[i + 1]

            # lấy predicate
            data = graph.G.get_edge_data(s, o)
            if data:
                if isinstance(data, dict) and "relation" in data:
                    lines.append(f"{s} --{data.get('relation', '')}--> {o}")
                else:
                    for _, attrs in data.items():
                        if isinstance(attrs, dict):
                            p = attrs.get("relation", "")
                        else:
                            p = str(attrs)
                        lines.append(f"{s} --{p}--> {o}")

    return "\n".join(lines)

class GraphRAG:
    def __init__(self, builder: GraphBuilder):
        self.builder = builder
        self.graph = builder.graph

    def retrieve_context(
        self,
        query: str,
        top_k_nodes: int = 3,
        max_depth: int = 2,
    ) -> str:
        """
        NodeRAG:
        query → embedding → seed nodes → BFS → context
        """

        seed_nodes = self.builder.find_similar_nodes(query, top_k=top_k_nodes)

        if not seed_nodes:
            return ""

        paths = bfs_paths(self.graph, seed_nodes, max_depth=max_depth)

        context = paths_to_text(self.graph, paths)

        return context

    def answer(
        self,
        query: str,
        model: str = "gpt-4o",
    ) -> Dict[str, Any]:

        context = self.retrieve_context(query)

        prompt = build_prompt(query, context)

        resp = client.chat.completions.create(
            model=model,
            temperature=0,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )

        answer = resp.choices[0].message.content if resp.choices else ""

        usage = None
        if hasattr(resp, "usage") and resp.usage:
            usage = {
                "prompt_tokens": resp.usage.prompt_tokens,
                "completion_tokens": resp.usage.completion_tokens,
            }

        return {
            "answer": answer.strip(),
            "usage": usage,
            "context": context  # debug / explain
        }
