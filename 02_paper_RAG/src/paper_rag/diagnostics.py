import logging
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from collections.abc import Generator

import psutil  # type: ignore
import requests  # type: ignore

from .paths import LOG_PATH

OLLAMA_PS = "http://localhost:11434/api/ps"
GB = 1024**3


def setup_logger(path: Path = LOG_PATH) -> logging.Logger:
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("diagnostics")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(path, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s | %(message)s"))
        logger.addHandler(handler)
    return logger


def read_memory() -> dict[str, float]:
    ram = psutil.virtual_memory()
    ollama = 0
    for proc in psutil.process_iter(["name", "exe", "memory_info"]):
        title = f"{proc.info['name']} {proc.info['exe']}".lower()
        if "ollama" in title and proc.info["memory_info"]:
            ollama += proc.info["memory_info"].rss
    return {
        "ram": (ram.total - ram.available) / GB, 
        "swap": psutil.swap_memory().used / GB,
        "ollama": ollama / GB,
    }


@contextmanager
def monitor_memory(
    interval: float = 0.2,
) -> Generator[dict[str, dict[str, float]], None, None]:
    start = read_memory()
    stats = {"start": start, "peak": dict(start)}
    stop = threading.Event()

    def update_peak() -> None:
        for key, value in read_memory().items():
            stats["peak"][key] = max(stats["peak"][key], value)

    def sample() -> None:
        while not stop.wait(interval):
            update_peak()

    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    try:
        yield stats
    finally:
        stop.set()
        thread.join()
        update_peak()


def format_memory(stats: dict[str, dict[str, float]]) -> str:
    start, peak = stats["start"], stats["peak"]
    return " | ".join(
        f"{key}: {start[key]:.2f} -> {peak[key]:.2f} GB" for key in start
    )


def log_run_header(
    logger: logging.Logger, rebuild_chroma: bool, batch_size: int
) -> None:
    logger.info(
        f"=== run start | batch_size: {batch_size} | "
        f"rebuild_chroma: {rebuild_chroma}"
    )


def log_article(
    logger: logging.Logger,
    article_name: str,
    chunks: list[dict[str, Any]],
    batches: int,
    preprocess_time: float,
    indexing_time: float,
    memory: dict[str, dict[str, float]],
) -> None:
    sizes = [len(ch["text"]) for ch in chunks]
    size_info = (
        f"min: {min(sizes)} | max: {max(sizes)} | "
        f"small: {sum(s < 200 for s in sizes)}"
        if sizes
        else "no chunks"
    )
    speed = len(chunks) / indexing_time if indexing_time else 0
    logger.info(
        f"{article_name:35} | chunks: {len(chunks):3} | batches: {batches:2} | "
        f"{size_info} | preprocessing: {preprocess_time:.3f}s | "
        f"indexing: {indexing_time:.3f}s | {speed:.2f} chunks/s | "
        f"{format_memory(memory)}"
    )


def log_model_info(logger: logging.Logger) -> None:
    try:
        response = requests.get(OLLAMA_PS, timeout=5)
        response.raise_for_status()
        models = response.json().get("models", [])
        if not models:
            logger.info("Ollama /api/ps: no models loaded")
        for model in models:
            logger.info(
                f"model: {model['name']} | size: {model['size'] / GB:.2f} GB | "
                f"size_vram: {model.get('size_vram', 0) / GB:.2f} GB"
            )
    except requests.RequestException as error:
        logger.warning(f"Ollama /api/ps unavailable: {error}")


def log_summary(
    logger: logging.Logger,
    total_chunks: int,
    total_batches: int,
    total_time: float,
    run_memory: dict[str, dict[str, float]],
) -> None:
    speed = total_chunks / total_time if total_time else 0
    logger.info(
        f"=== run end | chunks: {total_chunks} | batches: {total_batches} | "
        f"time: {total_time:.3f}s | {speed:.2f} chunks/s | "
        f"{format_memory(run_memory)}"
    )