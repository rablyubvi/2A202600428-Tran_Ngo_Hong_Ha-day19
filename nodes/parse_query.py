from typing import Dict
from openai import OpenAI

client = OpenAI()

def parse_query(state: Dict) -> Dict:
    q = state["query"]

    prompt = f"""
Extract key entities from the query.

Query: {q}

Return JSON:
{{"entities": ["..."]}}
"""

    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        messages=[{"role": "user", "content": prompt}]
    )

    import json
    try:
        data = json.loads(resp.choices[0].message.content)
        entities = data.get("entities", [])
    except:
        entities = []

    return {"entities": entities}