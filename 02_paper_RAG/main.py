import argparse
from time import perf_counter

from preprocessing import preprocess_paper
from indexing import build_collection, index_chunks
from diagnostics import (
    LOG_PATH, log_article, log_model_info, log_run_header,
    log_summary, monitor_memory, setup_logger,
)

PAPERS = {
    # 01. Transformer fundamentals and LLMs
    "attention_is_all_you_need": {
        "url": "https://arxiv.org/html/1706.03762v7",  # Attention is all you need (2017)
        "category": "transformer_fundamentals",
        "year": 2017,
    },
    "gpt3_few_shot_learners": {
        "url": "https://arxiv.org/html/2005.14165v4",  # GPT-3 (2020)
        "category": "transformer_fundamentals",
        "year": 2020,
    },
    "chinchilla_scaling_laws": {
        "url": "https://arxiv.org/html/2203.15556v1",  # Chinchilla (2022)
        "category": "transformer_fundamentals",
        "year": 2022,
    },
    # 02. Reasoning and instruction following
    "chain_of_thought": {
        "url": "https://arxiv.org/html/2201.11903v6",  # Chain-of-Thought (2022)
        "category": "reasoning_and_instruction_following",
        "year": 2022,
    },
    "instructgpt_rlhf": {
        "url": "https://arxiv.org/html/2203.02155v1",  # InstructGPT (2022)
        "category": "reasoning_and_instruction_following",
        "year": 2022,
    },
    "react_agents": {
        "url": "https://arxiv.org/html/2210.03629v3",  # ReAct (2022)
        "category": "reasoning_and_instruction_following",
        "year": 2022,
    },
    # 03. RAG and information retrieval
    "rag_lewis_2020": {
        "url": "https://arxiv.org/html/2005.11401v4",  # RAG, Lewis et al. (2020)
        "category": "rag_and_retrieval",
        "year": 2020,
    },
    "bge_m3_embeddings": {
        "url": "https://arxiv.org/html/2402.03216v2",  # BGE-M3 (2024)
        "category": "rag_and_retrieval",
        "year": 2024,
    },
    "lost_in_the_middle": {
        "url": "https://arxiv.org/html/2307.03172v3",  # Lost in the Middle (2023)
        "category": "rag_and_retrieval",
        "year": 2023,
    },
    "rag_survey_wu_2024": {
        "url": "https://arxiv.org/html/2407.13193v3",  # RAG survey, Wu et al. (2024)
        "category": "rag_and_retrieval",
        "year": 2024,
    },
    # 04. Attention optimization and inference engineering
    "flashattention": {
        "url": "https://arxiv.org/html/2205.14135v2",  # FlashAttention (2022)
        "category": "attention_optimization_and_inference",
        "year": 2022,
    },
    "gqa_kv_cache": {
        "url": "https://arxiv.org/html/2305.13245v3",  # GQA (2023)
        "category": "attention_optimization_and_inference",
        "year": 2023,
    },
    "pagedattention_vllm": {
        "url": "https://arxiv.org/html/2309.06180v1",  # PagedAttention / vLLM (2023)
        "category": "attention_optimization_and_inference",
        "year": 2023,
    },
    # 05. Modern reasoning and recurrent architectures
    "deepseek_r1": {
        "url": "https://arxiv.org/html/2501.12948v2",  # DeepSeek-R1 (2025)
        "category": "modern_reasoning_and_recurrent_architectures",
        "year": 2025,
    },
    "recurrent_depth_latent_reasoning": {
        "url": "https://arxiv.org/html/2502.05171v2",  # Recurrent Depth / Latent Reasoning (2025)
        "category": "modern_reasoning_and_recurrent_architectures",
        "year": 2025,
    },
    "depth_recurrent_kv_replay": {
        "url": "https://arxiv.org/html/2611.19446v1",  # KV Replay for Depth-Recurrent Language Models (2026)
        "category": "modern_reasoning_and_recurrent_architectures",
        "year": 2026,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--rebuild-md", 
        action="store_true", 
        help="Rebuild md-files from saved HTML",
    )
    parser.add_argument(
        "--rebuild-chroma", 
        action="store_true", 
        help="Rewhite chroma collection",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Size of batch for embeddings"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    
    collection = build_collection(args.rebuild_chroma)
    logger = setup_logger()
    log_run_header(
        logger, args.rebuild_chroma, args.batch_size
    )
    run_total = 0.0
    total_batches = 0
    total_chunks = 0

    with monitor_memory() as run_mem:
        for article_name, config in PAPERS.items():
            preprocess_start = perf_counter()
            chunks = preprocess_paper(
                article_name=article_name,
                url=config["url"],
                category=config["category"],
                year=config["year"],
                rebuild_md=args.rebuild_md,
            )
            preprocess_time = perf_counter() - preprocess_start

            with monitor_memory() as article_mem:
                indexing_start = perf_counter()
                index_chunks(
                    collection, 
                    chunks, 
                    batch_size=args.batch_size
                )
                indexing_time = perf_counter() - indexing_start

            article_batches = (
                (len(chunks) + args.batch_size - 1) // args.batch_size
                )
            total_chunks += len(chunks)
            total_batches += article_batches
            run_total += preprocess_time + indexing_time

            log_article(
                logger, 
                article_name, chunks,
                article_batches, preprocess_time,
                indexing_time, article_mem
            )
    log_model_info(logger)
    log_summary(
        logger, 
        total_chunks, total_batches,
        run_total, run_mem
    )
    print(f"Log: {LOG_PATH}")


if __name__ == "__main__":
    main()
