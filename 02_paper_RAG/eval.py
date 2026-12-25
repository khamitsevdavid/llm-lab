from typing import Any

from indexing import build_collection, get_embeddings


QUESTIONS: dict[str, list[dict[str, Any]]] = {

    "answerable": [
        {
            "id": "q01",
            "question_en": "What BLEU score does the big Transformer model achieve on the WMT 2014 English-to-German translation task?",
            "question_ru": "Какого значения BLEU достигла модель Transformer-big при переводе с английского на немецкий в WMT 2014?",
            "paper": "attention_is_all_you_need",
            "sections": ["Abstract", "Machine Translation"],
            "answer_en": "28.4 BLEU, a new state of the art, over 2.0 BLEU above the previous best (including ensembles).",
        },
        {
            "id": "q02",
            "question_en": "How many parameters does the largest GPT-3 model have?",
            "question_ru": "Сколько параметров у самой большой модели GPT-3?",
            "paper": "gpt3_few_shot_learners",
            "sections": ["Abstract", "Model and Architectures"],
            "answer_en": "175 billion parameters.",
        },
        {
            "id": "q03",
            "question_en": "For compute-optimal training, how should model size and the number of training tokens be scaled as the compute budget increases?",
            "question_ru": "Как должны масштабироваться размер модели и число обучающих токенов при увеличении вычислительного бюджета для достижения оптимальной эффективности обучения?",
            "paper": "chinchilla_scaling_laws",
            "sections": ["Abstract", "Introduction", "Optimal model scaling"],
            "answer_en": "Model size and the number of training tokens should be scaled in equal proportions.",
        },
        {
            "id": "q04",
            "question_en": "At roughly what model scale does chain-of-thought prompting start to yield performance gains?",
            "question_ru": "Примерно с какого размера модели prompting с цепочкой рассуждений начинает давать прирост качества?",
            "paper": "chain_of_thought",
            "sections": ["Results"],
            "answer_en": "~100B parameters; it is an emergent ability of model scale, small models do not benefit.",
        },
        {
            "id": "q05",
            "question_en": "What are the three steps used to align GPT-3 with human feedback in InstructGPT?",
            "question_ru": "Какие три этапа использовались в InstructGPT для настройки GPT-3 с помощью человеческой обратной связи?",
            "paper": "instructgpt_rlhf",
            "sections": ["Introduction", "High-level methodology"],
            "answer_en": "1) supervised fine-tuning (SFT) on labeler demonstrations; 2) reward model (RM) training on human rankings; 3) RL fine-tuning with PPO against the RM.",
        },
        {
            "id": "q06",
            "question_en": "What two things does ReAct generate in an interleaved manner, and what does each contribute?",
            "question_ru": "Какие два компонента ReAct генерирует попеременно и какую функцию выполняет каждый из них?",
            "paper": "react_agents",
            "sections": ["Abstract", "Introduction"],
            "answer_en": "Reasoning traces (induce, track and update action plans, handle exceptions) and task-specific actions (gather information from external sources, e.g. a Wikipedia API).",
        },
        {
            "id": "q07",
"question_en": "In the original RAG architecture, what are the parametric and non-parametric memories, and which components implement them?",
"question_ru": "Что представляют собой параметрическая и непараметрическая память в оригинальной архитектуре RAG и какие компоненты их реализуют?",
            "paper": "rag_lewis_2020",
            "sections": ["Abstract", "Introduction"],
            "answer_en": "Parametric: a pre-trained seq2seq model (BART). Non-parametric: a dense vector index of Wikipedia accessed with a pre-trained neural retriever (DPR).",
        },
        {
            "id": "q08",
            "question_en": "What three retrieval functionalities does BGE-M3 (M3-Embedding) unify in a single model?",
            "question_ru": "Какие три функции поиска объединяет BGE-M3 (M3-Embedding) в одной модели?",
            "paper": "bge_m3_embeddings",
            "sections": ["Abstract", "Hybrid Retrieval"],
            "answer_en": "Dense retrieval, sparse/lexical retrieval, and multi-vector retrieval (ColBERT-style late interaction).",
        },
        {
            "id": "q09",
            "question_en": "Where in a long input context do language models use relevant information best, and what shape does the performance curve have?",
            "question_ru": "В каких частях длинного контекста языковые модели лучше всего используют релевантную информацию и какую форму имеет кривая качества?",
            "paper": "lost_in_the_middle",
            "sections": ["Abstract", "Introduction", "Results and Discussion"],
            "answer_en": "At the very beginning or end of the context (primacy/recency bias); a U-shaped curve, performance degrades when the relevant information is in the middle.",
        },
        {
            "id": "q10",
            "question_en": "According to the RAG survey by Wu et al., what are the three types of retrieval fusion?",
            "question_ru": "Какие три типа объединения результатов поиска (retrieval fusion) выделяются в обзоре RAG Wu et al.?",
            "paper": "rag_survey_wu_2024",
            "sections": ["Overview of Retrieval-Augmented Generation", "Retrieval Fusions"],
            "answer_en": "Query-based fusion, logits-based fusion, and latent fusion.",
        },
        {
            "id": "q11",
            "question_en": "Why is FlashAttention faster than standard attention even though recomputation increases the number of FLOPs?",
            "question_ru": "Почему FlashAttention работает быстрее стандартного attention, несмотря на то что повторные вычисления увеличивают число операций (FLOPs)?",
            "paper": "flashattention",
            "sections": ["Introduction", "Tiling and Recomputation"],
            "answer_en": "It is IO-aware: tiling and recomputation avoid reading/writing the attention matrix to HBM; memory access, not FLOPs, is the bottleneck.",
        },
        {
            "id": "q12",
            "question_en": "How does grouped-query attention (GQA) organize query, key, and value heads?",
            "question_ru": "Как grouped-query attention (GQA) организует головы запросов, ключей и значений?",
            "paper": "gqa_kv_cache",
            "sections": ["Abstract", "Introduction", "Grouped-query attention"],
            "answer_en": "GQA divides query heads into G groups, each of which shares a single key head and value head. GQA-1 is equivalent to MQA, while GQA-H, where H is the total number of heads, is equivalent to MHA.",
        },
        {
            "id": "q13",
            "question_en": "Using the OPT-13B example, how can you derive the memory required to store the KV cache for one token in FP16? State the formula, explain each factor, and calculate the result.",
            "question_ru": "Используя пример OPT-13B, как вывести формулу расчёта памяти, необходимой для хранения KV-кэша одного токена в FP16? Запиши формулу, объясни каждый множитель и вычисли результат.",
            "paper": "pagedattention_vllm",
            "sections": ["3. Memory Challenges in LLM Serving"],
            "answer_en": "The KV-cache memory per token is calculated as M = 2 × hidden_size × number_of_layers × bytes_per_element. The factor 2 accounts for key and value vectors. For OPT-13B in FP16: M = 2 × 5120 × 40 × 2 = 819,200 bytes = 800 KiB (approximately 800 KB).",
        },
        {
            "id": "q14",
            "question_en": "What are the main stages of the training pipeline used to improve a reasoning model's conversational quality, language consistency, and alignment with human preferences?",
            "question_ru": "Какие основные этапы включает процесс обучения модели рассуждений для улучшения качества диалога, языковой согласованности и соответствия человеческим предпочтениям?",
            "paper": "deepseek_r1",
            "sections": ["3 DeepSeek-R1"],
            "answer_en": "1) Collect thousands of cold-start examples demonstrating conversational, human-aligned reasoning. 2) Apply RL to improve reasoning performance, conversational quality, and language consistency. 3) Perform rejection sampling and SFT using both reasoning and non-reasoning datasets to improve reasoning and writing capabilities. 4) Apply a second RL stage to improve helpfulness and harmlessness while further refining reasoning capabilities.",
        },
        {
            "id": "q15",
            "question_en": "How does the model increase test-time computation without generating additional tokens?",
            "question_ru": "Как модель увеличивает объём вычислений во время инференса, не генерируя дополнительных токенов?",
            "paper": "recurrent_depth_latent_reasoning",
            "sections": ["Abstract"],
            "answer_en": "By iterating a recurrent block in latent space, allowing the model to unroll to arbitrary depth at test time.",
        },
    ],

    "unanswerable": [
        {
            "id": "q16",
            "question_en": "How much did it cost in US dollars to train GPT-3?",
            "question_ru": "Сколько стоило обучение GPT-3 в долларах США?",
            "paper": None,
            "sections": [],
            "answer_en": None,
        },
        {
            "id": "q17",
            "question_en": "How many parameters does GPT-4 have?",
            "question_ru": "Сколько параметров у GPT-4?",
            "paper": None,
            "sections": [],
            "answer_en": None,
        },
        {
            "id": "q18",
            "question_en": "What weight decay value was used to train Llama 2?",
            "question_ru": "Какое значение weight decay использовалось при обучении Llama 2?",
            "paper": None,
            "sections": [],
            "answer_en": None,
        },
        {
            "id": "q19",
            "question_en": "What is the difference between TCP and UDP?",
            "question_ru": "В чём разница между протоколами TCP и UDP?",
            "paper": None,
            "sections": [],
            "answer_en": None,
        },
        {
            "id": "q20",
            "question_en": "How to cook traditional Ukrainian borscht?",
            "question_ru": "Как приготовить традиционный украинский борщ?",
            "paper": None,
            "sections": [],
            "answer_en": None,
        },
    ],
}


collection = build_collection(rebuild_chroma=False)


def show(q: dict, k: int = 5) -> None:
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

def evaluate(lang_key: str, k: int = 5) -> None:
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
        f"recall@1={top1:.2f}, ",
        f"recall@5={top5:.2f}",
    )

evaluate("question_en")
evaluate("question_ru")