import json
from pathlib import Path
from typing import Any

from paper_rag.rag.indexing import build_collection, get_embeddings


QUESTIONS: dict[str, list[dict[str, Any]]] = json.loads(
    Path(__file__).with_name("questions.json").read_text(encoding="utf-8")
)


def show(collection, q: dict, k: int = 5) -> None:
    print(f'\n{q["id"]} | expect: {q["paper"]} | {q["sections"]}')

    for lang_key in ("question_en", "question_ru"):
        question = q[lang_key]
        embedding = get_embeddings([question])
        res = collection.query(
            query_embeddings=embedding,
            n_results=k,
        )
        print(f'\n{question}')
        rows = zip(
            res["metadatas"][0],
            res["distances"][0],
            res["documents"][0],
        )
        for rank, (meta, dist, doc) in enumerate(rows, start=1):
            print(
                f'{rank}. {dist:.3f} | {meta["name"]} | {meta["path"]}\n',
                f'  {doc[:150]!r}'
            )


def first_hit(res, q: dict) -> int | None:
    for rank, meta in enumerate(res["metadatas"][0], start=1):
        right_paper = meta["name"] == q["paper"]
        right_section = any(
            s in meta["path"] for s in q["sections"]
        )
        if right_paper and right_section:
            return rank

    return None

def evaluate(collection, lang_key: str, k: int = 5) -> None:
    ranks = []

    for q in QUESTIONS["answerable"]:
        emb = get_embeddings([q[lang_key]])
        res = collection.query(
            query_embeddings=emb,
            n_results=k,
        )
        rank = first_hit(res, q)
        ranks.append(rank)
        print(q["id"], rank)

    top1 = sum(r == 1 for r in ranks) / len(ranks)
    top5 = sum(r is not None for r in ranks) / len(ranks)
    print(
        f"{lang_key}: ",
        f"hit_rate@1={top1:.2f}, ",
        f"hit_rate@5={top5:.2f}",
    )

def main():
    collection = build_collection(rebuild_chroma=False)

    evaluate(collection, "question_en")
    evaluate(collection, "question_ru")


if __name__ == "__main__":
    main()