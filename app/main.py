from app.graph import graph

if __name__ == "__main__":
    query = "Who founded the company that acquired YouTube?"

    result = graph.invoke({"query": query})

    print("\n=== ANSWER ===")
    print(result["answer"])

    print("\n=== DEBUG ===")
    print("Entities:", result.get("entities"))
    print("Used fallback:", result.get("used_fallback"))