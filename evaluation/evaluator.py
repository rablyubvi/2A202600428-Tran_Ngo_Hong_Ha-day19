from __future__ import annotations
import time
import json
from typing import List, Dict, Any, Callable, Optional
from openai import OpenAI

QAItem = Dict[str, str]  # {"question": "...", "answer": "..."}

def now_ms() -> float:
    return time.time() * 1000.0

def normalize_text(x: str) -> str:
    return (x or "").strip().lower()

class LLMJudge:
    """
    Chấm điểm accuracy 0/1 (đúng/sai) bằng LLM.
    Trả về:
      - correct: 0/1
      - rationale: ngắn gọn
    """

    def __init__(self, model: str = "gpt-4o-mini"):
        self.client = OpenAI()
        self.model = model

    def score(self, question: str, pred: str, truth: str) -> Dict[str, Any]:
        prompt = f"""
You are an evaluator.

Question:
{question}

Ground truth:
{truth}

Model answer:
{pred}

Task:
- Return JSON ONLY
- Decide if the answer is correct (1) or incorrect (0)
- Be strict

Format:
{{
  "correct": 0 or 1,
  "reason": "short explanation"
}}
"""
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            messages=[{"role": "user", "content": prompt}],
        )

        content = resp.choices[0].message.content if resp.choices else ""
        try:
            data = json.loads(content)
            return {
                "correct": int(data.get("correct", 0)),
                "reason": data.get("reason", ""),
            }
        except Exception:
            return {"correct": 0, "reason": "parse_error"}

def estimate_cost_from_usage(usage: Optional[Dict[str, int]]) -> float:
    """
    usage: {"prompt_tokens": x, "completion_tokens": y}
    Giá ước lượng (ví dụ):
      gpt-4o-mini: ~0.15$/1M input, 0.6$/1M output
    """
    if not usage:
        return 0.0

    in_tok = usage.get("prompt_tokens", 0)
    out_tok = usage.get("completion_tokens", 0)

    cost = (in_tok * 0.15 / 1_000_000) + (out_tok * 0.6 / 1_000_000)
    return cost

class RAGEvaluator:
    """
    graph_fn / flat_fn phải trả về:
    {
      "answer": "...",
      "usage": {"prompt_tokens": int, "completion_tokens": int}  # optional
    }
    """

    def __init__(
        self,
        graph_fn: Callable[[str], Dict[str, Any]],
        flat_fn: Callable[[str], Dict[str, Any]],
        judge: Optional[LLMJudge] = None,
    ):
        self.graph_fn = graph_fn
        self.flat_fn = flat_fn
        self.judge = judge or LLMJudge()


    def _run_one(self, fn: Callable, question: str) -> Dict[str, Any]:
        t0 = now_ms()
        out = fn(question)
        t1 = now_ms()

        answer = out.get("answer", "")
        usage = out.get("usage")

        latency = t1 - t0
        cost = estimate_cost_from_usage(usage)

        return {
            "answer": answer,
            "latency_ms": latency,
            "cost": cost,
        }


    def evaluate(
        self,
        dataset: List[QAItem],
        save_path: Optional[str] = None,
    ) -> Dict[str, Any]:

        results = []

        graph_correct = 0
        flat_correct = 0

        graph_latency = 0.0
        flat_latency = 0.0

        graph_cost = 0.0
        flat_cost = 0.0

        for item in dataset:
            q = item["question"]
            truth = item["answer"]

            g = self._run_one(self.graph_fn, q)
            f = self._run_one(self.flat_fn, q)

            g_score = self.judge.score(q, g["answer"], truth)
            f_score = self.judge.score(q, f["answer"], truth)

            graph_correct += g_score["correct"]
            flat_correct += f_score["correct"]

            graph_latency += g["latency_ms"]
            flat_latency += f["latency_ms"]

            graph_cost += g["cost"]
            flat_cost += f["cost"]

            results.append({
                "question": q,
                "truth": truth,
                "graph": {
                    **g,
                    **g_score,
                },
                "flat": {
                    **f,
                    **f_score,
                },
            })

        n = len(dataset)

        summary = {
            "n": n,
            "graph": {
                "accuracy": graph_correct / n,
                "avg_latency_ms": graph_latency / n,
                "total_cost": graph_cost,
            },
            "flat": {
                "accuracy": flat_correct / n,
                "avg_latency_ms": flat_latency / n,
                "total_cost": flat_cost,
            },
        }

        output = {
            "summary": summary,
            "details": results,
        }

        if save_path:
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(output, f, indent=2, ensure_ascii=False)

        return output