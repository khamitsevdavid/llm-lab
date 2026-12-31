import argparse
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import requests

from paper_rag.paths import LOGS_DIR
from paper_rag.rag.generation import (
    QWEN, NOT_FOUND, SYSTEM_PROMPT, Chunk, ask_llm, build_prompt, retrieve,
)
from paper_rag.rag.indexing import build_collection

QUESTIONS_PATH = Path(__file__).with_name("questions.json")
GROUPS = ("answerable", "unanswerable")
FLAGS = ("lang", "citation", "facts", "retrieval")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--temps", type=float, nargs="+", default=[0.0])
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--model", default=QWEN)
    p.add_argument("--lang", choices=["en", "ru"], default="en")
    p.add_argument("--ids", nargs="+")
    p.add_argument("--tag", default="run")
    p.add_argument("--report", type=Path, help="готовый .jsonl")
    return p.parse_args()


def load_cases(ids: list[str] | None = None) -> dict[str, dict[str, Any]]:
    data = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    cases = {
        q["id"]: {**q, "group": group}
        for group in GROUPS
        for q in data[group]
    }
    if ids:
        unknown = set(ids) - set(cases)
        if unknown:
            raise SystemExit(f"Нет таких id: {sorted(unknown)}")
        cases = {i: cases[i] for i in ids}
    return cases


def format_sources(chunks: list[Chunk]) -> list[dict[str, Any]]:
    return [
        {
            "name": ch.name,
            "path": ch.path,
            "distance": round(ch.distance, 5),
            "text": ch.text,
        }
        for ch in chunks
    ]


# проверки одного ответа

def get_status(r: dict[str, Any]) -> str:
    """error / refusal / mixed / answer."""
    if r["error"]:
        return "error"
    answer = r["answer"].strip()
    if answer.startswith(NOT_FOUND):
        return "refusal"
    return "mixed" if NOT_FOUND in answer else "answer"


def is_right_language(answer: str, lang: str) -> bool:
    if re.search(r"[\u4e00-\u9fff]", answer):
        return False
    has_cyrillic = bool(re.search(r"[а-яё]", answer, re.IGNORECASE))
    return has_cyrillic == (lang == "ru")


def is_cited(answer: str, k: int) -> bool:
    """Есть хотя бы одна ссылка и все номера существуют."""
    numbers = [
        int(n)
        for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", answer)
        for n in group.split(",")
    ]
    return bool(numbers) and all(1 <= n <= k for n in numbers)


def has_facts(answer: str, facts: list[str]) -> bool:
    text = re.sub(r"[{}]", "", answer).lower()
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)  # 819,200 -> 819200
    text = re.sub(r"(?<=\d),(?=\d)", ".", text)           # 28,4 -> 28.4
    return all(f.lower() in text for f in facts)


def is_retrieved(sources: list[dict[str, Any]], case: dict[str, Any]) -> bool:
    return any(
        s["name"] == case["paper"]
        and any(sec in s["path"] for sec in case["sections"])
        for s in sources
    )


def check(r: dict[str, Any], case: dict[str, Any]) -> dict[str, Any]:
    """None = проверка к этому ответу неприменима."""
    result: dict[str, Any] = dict.fromkeys(FLAGS)
    result["status"] = get_status(r)
    if case["group"] == "answerable":
        result["retrieval"] = is_retrieved(r["sources"], case)
    if result["status"] in ("answer", "mixed"):
        result["lang"] = is_right_language(r["answer"], r.get("lang", "en"))
        result["citation"] = is_cited(r["answer"], r["k"])
        if case.get("must_include"):
            result["facts"] = has_facts(r["answer"], case["must_include"])
    return result


# отчёт

def share(values: list[Any]) -> str:
    known = [v for v in values if v is not None]
    return f"{sum(known)}/{len(known)}" if known else "-"


def build_report(records: list[dict[str, Any]]) -> str:
    cases = load_cases()
    seen: set[str] = set()
    rows = []
    for r in records:
        rows.append({
            **r,
            **check(r, cases[r["id"]]),
            "cold": r["id"] not in seen,  # первый запрос идёт без кэша
        })
        seen.add(r["id"])

    lines = [
        "| T | группа | n | отказ | смесь | ошибки | язык ok "
        "| цитата ok | факты ok | retrieval | с, без 1-го |",
        "|---" * 11 + "|",
    ]
    for temp in sorted({r["temperature"] for r in rows}):
        for group in GROUPS:
            part = [
                r for r in rows
                if r["temperature"] == temp and r["group"] == group
            ]
            if not part:
                continue
            statuses = [r["status"] for r in part]
            warm = [
                r["elapsed_s"] for r in part
                if not r["cold"] and not r["error"]
            ]
            avg = f"{sum(warm) / len(warm):.1f}" if warm else "-"
            cells = [
                temp, group, len(part),
                statuses.count("refusal"),
                statuses.count("mixed"),
                statuses.count("error"),
                *[share([r[f] for r in part]) for f in FLAGS],
                avg,
            ]
            lines.append("| " + " | ".join(map(str, cells)) + " |")

    problems: dict[str, set[str]] = {}
    for r in rows:
        bad = [f for f in FLAGS if r[f] is False]
        wrong = "refusal" if r["group"] == "answerable" else "answer"
        if r["status"] in (wrong, "mixed", "error"):
            bad.append(r["status"])
        if bad:
            problems.setdefault(r["id"], set()).update(bad)

    lines += ["", "Проблемные вопросы:"]
    lines += [
        f"- {qid}: {', '.join(sorted(bad))}"
        for qid, bad in sorted(problems.items())
    ]
    return "\n".join(lines)


# прогон 

def run_llm(
        prompt: str, temperature: float, model: str, seed: int
) -> tuple[str, str | None, float]:
    t0 = perf_counter()
    try:
        answer = ask_llm(prompt, temperature, model=model, seed=seed)
        error = None
    except requests.RequestException as e:
        answer, error = "", str(e)
    return answer, error, perf_counter() - t0


def run(args: argparse.Namespace) -> None:
    cases = load_cases(args.ids)
    collection = build_collection(rebuild_chroma=False)

    print("Load model to Ollama...")
    _, err, _ = run_llm("ping", 0.0, args.model, 0)
    if err:
        raise SystemExit(f"Ollama unavailable: {err}")

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    jsonl_path = LOGS_DIR / f"{args.tag}_{stamp}.jsonl"
    md_path = jsonl_path.with_suffix(".md")
    meta = {
        "model": args.model,
        "k": args.k,
        "lang": args.lang,
        "prompt_hash": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()[:8],
    }
    total = len(cases) * len(args.temps) * args.runs
    records: list[dict[str, Any]] = []
    answers = [f"# {args.tag} ({stamp})", f"`{meta}`"]

    with jsonl_path.open("w", encoding="utf-8") as jf:
        for case in cases.values():
            question = case[f"question_{args.lang}"]
            chunks = retrieve(collection, question, k=args.k)
            prompt = build_prompt(question, chunks)
            sources = format_sources(chunks)
            answers.append(f"## {case['id']}: {question}")

            for temp in args.temps:
                for i in range(args.runs):
                    answer, error, elapsed = run_llm(
                        prompt, temp, args.model, seed=i
                    )
                    record = {
                        **meta,
                        "id": case["id"],
                        "group": case["group"],
                        "temperature": temp,
                        "iteration": i,
                        "question": question,
                        "answer": answer,
                        "error": error,
                        "elapsed_s": round(elapsed, 2),
                        "sources": sources,
                    }
                    jf.write(json.dumps(record, ensure_ascii=False) + "\n")
                    jf.flush()
                    records.append(record)
                    answers.append(f"### T={temp} run={i}\n\n{error or answer}")
                    print(f"\r{len(records)}/{total} {case['id']}   ",
                          end="", flush=True)

    report = build_report(records)
    md_path.write_text(
        "\n\n".join([answers[0], answers[1], report, *answers[2:]]),
        encoding="utf-8",
    )
    print(f"\n\n{report}\n\nLogs: {md_path}")


def main() -> None:
    args = parse_args()
    if args.report:
        with args.report.open(encoding="utf-8") as f:
            print(build_report([json.loads(line) for line in f]))
    else:
        run(args)


if __name__ == "__main__":
    main()