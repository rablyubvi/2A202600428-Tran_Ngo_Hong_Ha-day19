from __future__ import annotations
import os
from typing import List, Dict, Any
from openai import OpenAI
from app.config import vector_store
client = OpenAI()
from dotenv import load_dotenv
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
SYSTEM_PROMPT = """
You are a helpful assistant.
Answer the question using ONLY the provided context.
If the answer is not in the context, say "I don't know".
"""

def build_prompt(query: str, context_chunks: List[str]) -> str:
    context = "\n\n".join(context_chunks)

    return f"""
Context:
{context}

Question:
{query}

Answer:
"""
def flat_rag_pipeline(
    query: str,
    k: int = 3,
    model: str = "gpt-4o-mini"
) -> Dict[str, Any]:
    """
    Flat RAG baseline

    Returns:
    {
      "answer": "...",
      "usage": {optional}
    }
    """

    chunks = vector_store.search(query, k=k)

    prompt = build_prompt(query, chunks)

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
    }