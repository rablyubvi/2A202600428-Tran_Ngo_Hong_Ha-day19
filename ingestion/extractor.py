from __future__ import annotations

import json
import re
import time
from typing import List, Dict, Any, Optional

from openai import OpenAI

try:
    from google import genai
    _HAS_GENAI = True
except Exception:
    _HAS_GENAI = False

DEFAULT_MODEL_OPENAI = "gpt-4o-mini"
DEFAULT_MODEL_GEMINI = "gemini-1.5-flash"

ALLOWED_RELATIONS = [
    "FOUNDED_BY",
    "CEO_OF",
    "ACQUIRED",
    "ACQUIRED_BY",
    "LOCATED_IN",
    "COMPETES_WITH",
    "HAS_PRODUCT",
    "PART_OF",
]

SYSTEM_PROMPT = """
You are an information extraction system.
Extract structured knowledge as triples from the given text.

Rules:
- Output STRICT JSON only (no explanation)
- Extract entities and relations as triples
- Use ONLY allowed relation types
- Normalize entity names (e.g., "Google Inc." -> "Google")
- Avoid duplicates
- If no relation found, return empty list

Schema:
{
  "triples": [
    {
      "subject": "string",
      "predicate": "RELATION_TYPE",
      "object": "string"
    }
  ]
}
"""

def build_user_prompt(text: str) -> str:
    return f"""
Allowed relations:
{", ".join(ALLOWED_RELATIONS)}

Text:
\"\"\"
{text}
\"\"\"

Extract triples.
"""

def _safe_json_load(s: str) -> Dict[str, Any]:
    """
    Robust JSON parser:
    - strip code fences
    - fallback empty if invalid
    """
    if not s:
        return {"triples": []}

    # remove ```json ... ```
    s = re.sub(r"```.*?```", "", s, flags=re.DOTALL).strip()

    try:
        data = json.loads(s)
        if isinstance(data, dict) and "triples" in data:
            return data
    except Exception:
        pass

    return {"triples": []}


def _dedupe_triples(triples: List[Dict[str, str]]) -> List[Dict[str, str]]:
    seen = set()
    out = []
    for t in triples:
        key = (t.get("subject"), t.get("predicate"), t.get("object"))
        if key not in seen:
            seen.add(key)
            out.append(t)
    return out

def extract_with_openai(
    text: str,
    model: str = DEFAULT_MODEL_OPENAI,
    client: Optional[OpenAI] = None,
) -> List[Dict[str, str]]:
    client = client or OpenAI()

    resp = client.chat.completions.create(
        model=model,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(text)},
        ],
    )

    content = resp.choices[0].message.content if resp.choices else ""
    data = _safe_json_load(content)

    triples = data.get("triples", [])
    triples = [
        {
            "subject": t.get("subject", "").strip(),
            "predicate": t.get("predicate", "").strip(),
            "object": t.get("object", "").strip(),
        }
        for t in triples
        if t.get("predicate") in ALLOWED_RELATIONS
    ]

    return _dedupe_triples(triples)

def extract_with_gemini(
    text: str,
    model: str = DEFAULT_MODEL_GEMINI,
) -> List[Dict[str, str]]:
    if not _HAS_GENAI:
        raise RuntimeError("google-genai not installed")

    client = genai.Client()

    prompt = SYSTEM_PROMPT + "\n\n" + build_user_prompt(text)

    resp = client.models.generate_content(
        model=model,
        contents=prompt,
    )

    content = getattr(resp, "text", "") or ""
    data = _safe_json_load(content)

    triples = data.get("triples", [])
    triples = [
        {
            "subject": t.get("subject", "").strip(),
            "predicate": t.get("predicate", "").strip(),
            "object": t.get("object", "").strip(),
        }
        for t in triples
        if t.get("predicate") in ALLOWED_RELATIONS
    ]

    return _dedupe_triples(triples)


def extract_triples(
    text: str,
    model_name: str = DEFAULT_MODEL_OPENAI,
    max_retries: int = 2,
) -> List[Dict[str, str]]:
    """
    Auto route:
    - gemini* → Gemini
    - else → OpenAI
    """

    for attempt in range(max_retries + 1):
        try:
            if model_name.startswith("gemini"):
                return extract_with_gemini(text, model=model_name)
            else:
                return extract_with_openai(text, model=model_name)

        except Exception as e:
            if attempt == max_retries:
                return []
            time.sleep(1.5 * (attempt + 1))

    return []

def extract_batch(
    texts: List[str],
    model_name: str = DEFAULT_MODEL_OPENAI,
) -> List[List[Dict[str, str]]]:
    results = []
    for t in texts:
        triples = extract_triples(t, model_name=model_name)
        results.append(triples)
    return results

if __name__ == "__main__":
    sample = """
    Google was founded by Larry Page and Sergey Brin.
    Google acquired YouTube in 2006.
    """

    triples = extract_triples(sample)

    print(json.dumps(triples, indent=2, ensure_ascii=False))