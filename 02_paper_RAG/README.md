# Paper RAG

Локальный RAG-ассистент по 16 статьям об LLM, reasoning и retrieval.
Отвечает на вопросы со ссылками на фрагменты (`[1]..[k]`) и отказывается через `NOT_FOUND`, если ответа в контексте нет.

**Python 3.12 · Ollama · BGE-M3 · ChromaDB · Qwen 2.5 7B**

`arXiv HTML → Markdown (с LaTeX) → чанки по разделам → BGE-M3 → ChromaDB → Qwen 2.5 7B (ответ с цитатами)`

## Запуск

Нужен запущенный [Ollama](https://ollama.com).

```bash
git clone https://github.com/khamitsevdavid/llm-lab.git
cd llm-lab/02_paper_RAG
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e .
ollama pull bge-m3
ollama pull qwen2.5:7b

python main.py                                   # скачивание статей и индексация
python evaluation/eval_retrieval.py              # оценка поиска
python evaluation/eval_generation.py --tag run   # оценка генерации (EN, T=0.0)
```

После изменений в разборе или чанкинге:
`python main.py --rebuild-md --rebuild-chroma`

## Качество

**Поиск (15 вопросов, 793 чанка):**

| Hit Rate | EN | RU |
|---|---:|---:|
| @1 | 0.73 | 0.53 |
| @5 | 1.00 | 0.93 |

**Генерация (`qwen2.5:7b`, EN, `T=0.0`, `k=5`, 20 вопросов):**

| Метрика | Значение |
|---|---:|
| Отказы на `unanswerable` | 5/5 |
| Отказы на `answerable` | 1/15 |
| Язык ответа | 13/13 *(было 12/28)* |
| Валидные цитаты (`[1]..[k]`) | 12/13 |
| Факты (`must_include`) | 11/13 |

1 вопрос (`q13`) отвалился по таймауту 120 с на Mac M1 и не вошёл в три нижние метрики.
Подробности и разбор ошибок — в [evaluation/RESULTS.md](evaluation/RESULTS.md).

<details>
<summary>16 статей корпуса</summary>

- **Основы:** [Attention Is All You Need](https://arxiv.org/abs/1706.03762), [GPT-3](https://arxiv.org/abs/2005.14165), [Chinchilla](https://arxiv.org/abs/2203.15556)
- **Reasoning:** [Chain-of-Thought](https://arxiv.org/abs/2201.11903), [InstructGPT](https://arxiv.org/abs/2203.02155), [ReAct](https://arxiv.org/abs/2210.03629)
- **RAG:** [RAG](https://arxiv.org/abs/2005.11401), [BGE-M3](https://arxiv.org/abs/2402.03216), [Lost in the Middle](https://arxiv.org/abs/2307.03172), [RAG Survey](https://arxiv.org/abs/2407.13193)
- **Inference:** [FlashAttention](https://arxiv.org/abs/2205.14135), [GQA](https://arxiv.org/abs/2305.13245), [PagedAttention](https://arxiv.org/abs/2309.06180)
- **Новые архитектуры:** [DeepSeek-R1](https://arxiv.org/abs/2501.12948), [Recurrent Depth](https://arxiv.org/abs/2502.05171), [KV Replay](https://arxiv.org/abs/2611.19446)

</details>

## Roadmap

Оценка ответов (LLM-as-a-Judge) → BM25, hybrid search, reranking → LangGraph → API и Docker