from typing import Dict
from openai import OpenAI

client = OpenAI()

def generate_answer(state: Dict) -> Dict:
    q = state["query"]
    ctx = state["context"]

    prompt = f"""
Answer the question using the context.

Context:
{ctx}

Question:
{q}
"""

    resp = client.chat.completions.create(
        model="gpt-4o",
        temperature=0,
        messages=[{"role": "user", "content": prompt}]
    )

    answer = resp.choices[0].message.content
    return {"answer": answer}