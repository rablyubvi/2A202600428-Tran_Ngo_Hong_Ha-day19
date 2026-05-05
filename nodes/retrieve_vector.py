from typing import Dict
from app.config import vector_store

def retrieve_vector(state: Dict) -> Dict:
    query = state["query"]
    results = vector_store.search(query, k=3)

    return {
        "vector_context": results,
        "used_fallback": True
    }