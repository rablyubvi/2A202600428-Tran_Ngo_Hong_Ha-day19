from langgraph.graph import StateGraph, END
from app.state import GraphState

from nodes.parse_query import parse_query
from nodes.retrieve_graph import retrieve_graph
from nodes.retrieve_vector import retrieve_vector
from nodes.aggregate_context import aggregate_context
from nodes.generate_answer import generate_answer


def should_fallback(state: GraphState):
    if not state.get("graph_context"):
        return "vector"
    return "aggregate"


builder = StateGraph(GraphState)

builder.add_node("parse", parse_query)
builder.add_node("graph", retrieve_graph)
builder.add_node("vector", retrieve_vector)
builder.add_node("aggregate", aggregate_context)
builder.add_node("generate", generate_answer)

builder.set_entry_point("parse")

builder.add_edge("parse", "graph")

builder.add_conditional_edges(
    "graph",
    should_fallback,
    {
        "vector": "vector",
        "aggregate": "aggregate"
    }
)

builder.add_edge("vector", "aggregate")
builder.add_edge("aggregate", "generate")
builder.add_edge("generate", END)

graph = builder.compile()