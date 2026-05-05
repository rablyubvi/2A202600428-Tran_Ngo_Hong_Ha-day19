from typing import TypedDict, List, Dict, Any, Optional

class GraphState(TypedDict, total=False):
    query: str

    entities: List[str]

    graph_paths: List[List[str]]
    graph_context: List[str]
    vector_context: List[str]

    context: str

    answer: str

    used_fallback: bool