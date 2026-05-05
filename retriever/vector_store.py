from typing import List
from openai import OpenAI

class SimpleVectorStore:
    def __init__(self):
        self.texts: List[str] = []
        self.embs: List[List[float]] = []
        self.client = OpenAI()

    def add(self, texts: List[str]):
        for t in texts:
            emb = self.client.embeddings.create(
                model="text-embedding-3-small",
                input=t
            ).data[0].embedding
            self.texts.append(t)
            self.embs.append(emb)

    def _cosine(self, a, b):
        import numpy as np
        a, b = np.array(a), np.array(b)
        return (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)

    def search(self, query: str, k: int = 3) -> List[str]:
        q_emb = self.client.embeddings.create(
            model="text-embedding-3-small",
            input=query
        ).data[0].embedding

        scores = [(self._cosine(q_emb, e), i) for i, e in enumerate(self.embs)]
        scores.sort(reverse=True)
        return [self.texts[i] for _, i in scores[:k]]