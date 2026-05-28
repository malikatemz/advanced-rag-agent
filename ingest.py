"""
ingest.py - Ingest documents into the ChromaDB vector store.
Usage:
  python ingest.py --source docs/ --type directory
  python ingest.py --source report.pdf --type file
  python ingest.py --source https://example.com/page --type url
"""
import argparse, os, glob
import chromadb
from chromadb.utils import embedding_functions

CHROMA_PATH = "./chroma_db"
COLLECTION = "rag_documents"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100

def get_collection():
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    ef = embedding_functions.DefaultEmbeddingFunction()
    return client.get_or_create_collection(COLLECTION, embedding_function=ef)

def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end])
        start += size - overlap
    return chunks

def ingest_text(text: str, source: str, collection):
    chunks = chunk_text(text)
    ids = [f"{source}::{i}" for i in range(len(chunks))]
    metas = [{"source": source, "chunk": i} for i in range(len(chunks))]
    collection.upsert(documents=chunks, ids=ids, metadatas=metas)
    return len(chunks)

def ingest_file(path: str, collection):
    with open(path, errors="replace") as f:
        text = f.read()
    n = ingest_text(text, path, collection)
    print(f"  Ingested {path} ({n} chunks)")

def ingest_url(url: str, collection):
    import requests
    from bs4 import BeautifulSoup
    r = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
    soup = BeautifulSoup(r.text, "html.parser")
    for tag in soup(["script","style","nav","footer"]):
        tag.decompose()
    text = " ".join(soup.get_text(separator=" ").split())
    n = ingest_text(text, url, collection)
    print(f"  Ingested {url} ({n} chunks)")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument("--type", choices=["file","directory","url"], required=True)
    args = p.parse_args()
    col = get_collection()
    if args.type == "file":
        ingest_file(args.source, col)
    elif args.type == "directory":
        for f in glob.glob(f"{args.source}/**/*.txt", recursive=True) + glob.glob(f"{args.source}/**/*.md", recursive=True):
            ingest_file(f, col)
    elif args.type == "url":
        ingest_url(args.source, col)
    print(f"Index now has {col.count()} chunks total.")
