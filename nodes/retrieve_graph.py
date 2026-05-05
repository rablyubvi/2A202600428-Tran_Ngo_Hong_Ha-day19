from typing import Dict
from graph.traversal import bfs_paths, paths_to_text
from app.config import graph_store

def retrieve_graph(state: Dict) -> Dict:
    entities = state.get("entities", [])
    all_paths = []

    for e in entities:
        paths = bfs_paths(graph_store, e, max_hops=2)
        all_paths.extend(paths)

    texts = paths_to_text(graph_store, all_paths)

    return {
        "graph_paths": all_paths,
        "graph_context": texts
    }