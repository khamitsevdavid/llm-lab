from chromadb import Collection
from typing import Any
import chromadb
import requests

OLLAMA = "http://localhost:11434/api/embed"
BGE = "bge-m3:latest"


def get_embeddings(text: str) -> list[float]:
    response = requests.post(
        OLLAMA,
        json={
            "model": BGE,
            "input": text,
            "truncate": False,
            "options": {"num_ctx": 8192, "num_batch": 8192},
        },
        timeout=60
    )
    if not response.ok:
        print(response.status_code, len(text), response.text)
        print(text[:500])
    response.raise_for_status()
    result = response.json()
    return result["embeddings"][0]


def build_collection(rebuild_chroma: bool) -> Collection:
    client = chromadb.PersistentClient(path='chroma')
    if rebuild_chroma:
        print('Rebuilding collection...')
        client.get_or_create_collection(
            name="papers",
            configuration={"hnsw": {"space": "cosine"}},
            embedding_function=None
        )
        client.delete_collection(name='papers')
        
    collection = client.get_or_create_collection(
        name="papers",
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None
    )
    return collection



def index_papers(collection: Collection, chunks: list[dict[str, Any]]) -> None:
    for chunk in chunks:
        collection.upsert(
            ids=[chunk["id"]],
            documents=[chunk["text"]],
            embeddings=[get_embeddings(chunk["text"])],
            metadatas=[chunk["metadata"]]
        )
    
