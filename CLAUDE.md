# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository Purpose

This is a structured Korean-language AI/Python learning curriculum, covering six progressive modules from Python fundamentals through LLM fine-tuning. It is not a production application — there is no build system, test suite, or package configuration.

## Module Structure

| Module | Topic |
|--------|-------|
| `1_Python/` | Python fundamentals: variables, functions, classes, file I/O, modules |
| `2_DataAnalysis/` | NumPy, Pandas, text preprocessing, statistical analysis |
| `3_LLM/` | LangChain, OpenAI API, speech/image processing |
| `4_PromptEngineering/` | Prompt templates, ReAct agents, tool calling, report generation |
| `5_RAG/` | RAG pipelines, embeddings, vector search, multimodal RAG |
| `6_FineTuning/` | Fine-tuning, LoRA, instruction tuning, domain adaptation |

## Notebook Conventions

- Notebooks come in pairs: a problem version and a `[정답]` (answer) version
- `[실습]` = practice exercise, `[정답]` = completed solution
- Notebook content, comments, and variable names are primarily in Korean

## API Keys

Each module that uses external APIs has a `.env` file:
- `OPENAI_API_KEY` — OpenAI (GPT models, embeddings, Whisper, DALL-E)
- `GOOGLE_API_KEY` — Gemini models
- `TAVILY_API_KEY` — Tavily web search (used in agent notebooks)

Load keys in notebooks with `python-dotenv`:
```python
from dotenv import load_dotenv
load_dotenv()
```

## Running Notebooks

Launch Jupyter from the relevant module directory or the root:
```bash
jupyter notebook
# or
jupyter lab
```

## Python Utility Scripts (`1_Python/`)

- `utils.py` — Text utilities: email extraction, Korean text parsing, timestamped filename generation
- `temp_text_utils.py` — Korean syllable counting, number extraction from text
- `hello.py` — Hello world example

Run scripts directly:
```bash
python 1_Python/utils.py
```

## Key Libraries Used

- **LangChain / LangGraph** — agent orchestration, chains, tools, memory
- **OpenAI SDK** — direct API calls alongside LangChain wrappers
- **Pandas / NumPy** — data manipulation in module 2
- **FAISS / Chroma** — vector stores in RAG module
- **Transformers / PEFT** — fine-tuning in module 6
