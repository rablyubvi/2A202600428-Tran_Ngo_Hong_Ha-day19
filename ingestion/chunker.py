from __future__ import annotations
from typing import List
import re
import tiktoken

DEFAULT_MODEL = "gpt-4o-mini"
CHUNK_SIZE = 300
CHUNK_OVERLAP = 50


def get_tokenizer(model: str = DEFAULT_MODEL):
    return tiktoken.encoding_for_model(model)


def count_tokens(text: str, tokenizer) -> int:
    return len(tokenizer.encode(text))

def split_sentences(text: str) -> List[str]:
    """
    Tách câu để giữ semantic coherence
    """
    sentences = re.split(r'(?<=[.!?])\s+', text)
    return [s.strip() for s in sentences if len(s.strip()) > 20]

def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
    model: str = DEFAULT_MODEL
) -> List[str]:
    """
    Chunk text theo token-aware sliding window + sentence boundary
    """

    tokenizer = get_tokenizer(model)
    sentences = split_sentences(text)

    chunks = []
    current_chunk = []
    current_tokens = 0

    for sent in sentences:
        sent_tokens = count_tokens(sent, tokenizer)

        # nếu 1 câu quá dài → cắt thô
        if sent_tokens > chunk_size:
            words = sent.split()
            temp = []
            for w in words:
                temp.append(w)
                if count_tokens(" ".join(temp), tokenizer) >= chunk_size:
                    chunks.append(" ".join(temp))
                    temp = []
            if temp:
                chunks.append(" ".join(temp))
            continue

        # nếu thêm vào vượt size → push chunk
        if current_tokens + sent_tokens > chunk_size:
            chunks.append(" ".join(current_chunk))

            # overlap: giữ lại 1 phần cuối
            overlap_chunk = []
            overlap_tokens = 0

            for s in reversed(current_chunk):
                s_tokens = count_tokens(s, tokenizer)
                if overlap_tokens + s_tokens > overlap:
                    break
                overlap_chunk.insert(0, s)
                overlap_tokens += s_tokens

            current_chunk = overlap_chunk
            current_tokens = overlap_tokens

        # add sentence
        current_chunk.append(sent)
        current_tokens += sent_tokens

    # push last
    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks

def chunk_with_metadata(
    title: str,
    text: str,
) -> List[dict]:
    """
    Dùng cho FlatRAG nâng cao (có context tốt hơn)
    """

    chunks = chunk_text(text)

    return [
        {
            "text": c,
            "metadata": {
                "title": title
            }
        }
        for c in chunks
    ]

if __name__ == "__main__":
    sample = """
    Google is an American multinational technology company.
    It was founded by Larry Page and Sergey Brin.
    Google acquired YouTube in 2006.
    """

    chunks = chunk_text(sample)

    print("\n=== CHUNKS ===")
    for i, c in enumerate(chunks):
        print(f"\n[{i}] {c}")