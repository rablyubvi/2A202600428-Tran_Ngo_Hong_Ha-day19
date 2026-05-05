import pickle
from typing import List
from openai import OpenAI
import os
from openai import OpenAI
import numpy as np

client = OpenAI()

class SimpleVectorStore:

    def __init__(self):
        self.texts: List[str] = []
        self.embeddings: List[List[float]] = []
        self.client = OpenAI()

    def _embed_batch(self, texts: List[str]) -> List[List[float]]:
        response = self.client.embeddings.create(
            model="text-embedding-3-small",
            input=texts
        )
        return [item.embedding for item in response.data]

    def add(self, texts: List[str]):
        if not texts:
            return

        embeddings = self._embed_batch(texts)

        self.texts.extend(texts)
        self.embeddings.extend(embeddings)

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))

    def search(self, query: str, k: int = 5) -> List[str]:
        if not self.texts:
            return []

        q_emb = self._embed_batch([query])[0]
        q_emb = np.array(q_emb)

        scores = []
        for i, emb in enumerate(self.embeddings):
            emb = np.array(emb)
            sim = self._cosine_similarity(q_emb, emb)
            scores.append((sim, self.texts[i]))

        scores.sort(key=lambda x: x[0], reverse=True)

        return [text for _, text in scores[:k]]

    def save(self, path: str):
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "store.pkl"), "wb") as f:
            pickle.dump({
                "texts": self.texts,
                "embeddings": self.embeddings
            }, f)

    def load(self, path: str):
        with open(os.path.join(path, "store.pkl"), "rb") as f:
            data = pickle.load(f)
            self.texts = data["texts"]
            self.embeddings = data["embeddings"]