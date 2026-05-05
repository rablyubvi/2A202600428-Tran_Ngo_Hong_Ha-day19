from ingestion.crawler import crawl_corpus
from ingestion.chunker import chunk_text  
from app.config import vector_store

seeds = ["Google", "Microsoft", "Apple Inc.", "Amazon (company)"]

corpus = crawl_corpus(seeds, max_pages=10)

chunks = []
for doc in corpus:
    chunks.extend(chunk_text(doc["text"]))

vector_store.add(chunks)

print(f"Indexed {len(chunks)} chunks")