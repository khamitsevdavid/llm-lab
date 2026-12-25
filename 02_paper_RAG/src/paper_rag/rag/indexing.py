from typing import Any

import chromadb
import requests

from chromadb import Collection

from ..paths import CHROMA_DIR

OLLAMA = "http://localhost:11434/api/embed"
BGE = "bge-m3:latest"
NOMIC = "nomic-embed-text:latest"


def get_embeddings(texts: list[str], embed_model: str = BGE) -> list[list[float]]:
    response = requests.post(
        OLLAMA,
        json={
            "model": embed_model,
            "input": texts,
            "truncate": False,
            "options": {"num_ctx": 8192, "num_batch": 8192},
        },
        timeout=60
    )
    if not response.ok:
        print(f"HTTP {response.status_code}")
        print(response.text[:1000])
        if texts:
            print("First text:", texts[0][:500])
            
    response.raise_for_status()
    embeddings = response.json()["embeddings"]
    if len(embeddings) != len(texts):
        raise RuntimeError(
            f"Expected {len(texts)} embeddings, got {len(embeddings)}"
        )

    return embeddings


def build_collection(rebuild_chroma: bool) -> Collection:
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    if rebuild_chroma:
        print("Rebuilding collection...")
        collection_names = {
            collection.name
            for collection in client.list_collections()
        }
        if "papers" in collection_names:
            client.delete_collection(name="papers")
        
    collection = client.get_or_create_collection(
        name="papers",
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None
    )
    return collection


def index_chunks(
    collection: Collection, 
    chunks: list[dict[str, Any]],
    batch_size: int = 8,
) -> None:
    if batch_size < 1:
        raise ValueError(
            "Invalid batch_size: expected >= 1"
        )
    for start in range(0, len(chunks), batch_size):
        stop = start + batch_size
        batch = chunks[start:stop]
        texts = [ch["text"] for ch in batch]
        embeddings = get_embeddings(texts)
        # После изменения нарезки запускаю с --rebuild-chroma (коллекция пересоздаётся),
        # поэтому старые чанки здесь не чищу. Это осознанное решение.
        collection.upsert(
            ids=[ch["id"] for ch in batch],
            documents=texts,
            embeddings=embeddings,
            metadatas=[ch["metadata"] for ch in batch],
        )
    
