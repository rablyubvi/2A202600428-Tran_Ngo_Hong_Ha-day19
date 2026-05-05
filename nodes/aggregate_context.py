from typing import Dict

def aggregate_context(state: Dict) -> Dict:
    graph_ctx = state.get("graph_context", [])
    vector_ctx = state.get("vector_context", [])

    if graph_ctx:
        context = "\n".join(graph_ctx)
        used_fallback = False
    else:
        context = "\n".join(vector_ctx)
        used_fallback = True

    return {
        "context": context,
        "used_fallback": used_fallback
    }