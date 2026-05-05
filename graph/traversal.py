from typing import List
from .storage import GraphStore

def bfs_paths(graph: GraphStore, start: str, max_hops: int = 2) -> List[List[str]]:
    paths = []
    queue = [(start, [start])]
    visited = set([start])

    while queue:
        node, path = queue.pop(0)

        if len(path) - 1 >= max_hops:
            paths.append(path)
            continue

        for nei in graph.neighbors(node):
            if nei not in visited:
                visited.add(nei)
                queue.append((nei, path + [nei]))

    return paths


def paths_to_text(graph: GraphStore, paths: List[List[str]]) -> List[str]:
    texts = []
    for path in paths:
        if len(path) < 2:
            continue
        parts = []
        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]
            rel = graph.edge_label(u, v)
            parts.append(f"{u} --{rel}--> {v}")
        texts.append(" ; ".join(parts))
    return texts