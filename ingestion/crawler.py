from __future__ import annotations

import requests
from typing import List, Dict, Set
from bs4 import BeautifulSoup
import time

WIKI_API = "https://en.wikipedia.org/w/api.php"

def fetch_page_html(title: str) -> str:
    params = {
        "action": "parse",
        "page": title,
        "format": "json",
        "prop": "text",
    }

    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; GraphRAGBot/1.0)"
    }

    res = requests.get(WIKI_API, params=params, headers=headers)

    # 🔥 DEBUG
    if res.status_code != 200:
        raise ValueError(f"HTTP {res.status_code}")

    try:
        data = res.json()
    except Exception:
        print("RAW RESPONSE:", res.text[:200])
        raise ValueError("Response is not JSON")

    if "error" in data:
        raise ValueError(f"Page not found: {title}")

    return data["parse"]["text"]["*"]

def clean_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")

    for tag in soup(["sup", "table", "style", "script"]):
        tag.decompose()

    text = soup.get_text(separator="\n")

    lines = [line.strip() for line in text.split("\n")]
    lines = [line for line in lines if len(line) > 50]

    return "\n".join(lines)

def extract_links(html: str, limit: int = 10) -> List[str]:
    soup = BeautifulSoup(html, "html.parser")
    links = []

    for a in soup.find_all("a", href=True):
        href = a["href"]

        if href.startswith("/wiki/") and ":" not in href:
            title = href.replace("/wiki/", "")
            title = title.replace("_", " ")

            if title not in links:
                links.append(title)

        if len(links) >= limit:
            break

    return links

def crawl_page(title: str) -> Dict:
    html = fetch_page_html(title)
    text = clean_text(html)
    links = extract_links(html)

    return {
        "title": title,
        "text": text,
        "links": links
    }

def crawl_corpus(
    seed_titles: List[str],
    max_pages: int = 20,
    sleep_sec: float = 0.5
) -> List[Dict]:
    visited: Set[str] = set()
    queue: List[str] = list(seed_titles)
    results: List[Dict] = []

    while queue and len(results) < max_pages:
        title = queue.pop(0)

        if title in visited:
            continue

        try:
            page = crawl_page(title)
            results.append(page)
            visited.add(title)

            for link in page["links"]:
                if link not in visited:
                    queue.append(link)

        except Exception as e:
            print(f"[ERROR] {title}: {e}")

        time.sleep(sleep_sec)

    return results

def save_corpus(data: List[Dict], path: str):
    import json
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    seeds = [
        "Google",
        "Microsoft",
        "Apple Inc.",
        "Amazon (company)"
    ]

    corpus = crawl_corpus(seeds, max_pages=5)

    for doc in corpus:
        print("\n====", doc["title"], "====")
        print(doc["text"][:500])

    save_corpus(corpus, "data/raw/wiki_corpus.json")