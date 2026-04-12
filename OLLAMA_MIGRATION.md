# 폐쇄망 Ollama 전환 작업 내역

> 작성자: Claude (Anthropic)  
> 작업 목적: 사내 폐쇄망 환경에서 OpenAI / Google Gemini 등 외부 공개 API 대신  
> 사내 Ollama 서버를 통해 LLM을 사용할 수 있도록 전체 노트북 코드를 전환

---

## 1. 배경 및 목적

| 항목 | 내용 |
|------|------|
| 환경 | 사내 폐쇄망 (인터넷 외부 API 접속 불가) |
| 기존 모델 | OpenAI GPT 계열, Google Gemini 계열 |
| 대체 모델 | 사내 Ollama 서버 (`qwen2.5-14b-inst-q4-k-m-rocky`) |
| 임베딩 대체 | `nomic-embed-text` (Ollama 서버 내 임베딩 모델) |

---

## 2. Ollama 서버 접속 정보

모든 접속 정보는 각 모듈 디렉토리의 `.env` 파일에 저장되어 있습니다.  
코드에서는 하드코딩 없이 `os.getenv()`로 읽어옵니다.

```env
# LLM 모델 설정
OLLAMA_MODEL="qwen2.5-14b-inst-q4-k-m-rocky"
OLLAMA_BASE_URL="http://12.127.197.165:11434"

# 임베딩 모델 설정 (RAG 모듈 전용)
OLLAMA_EMB_MODEL="nomic-embed-text"
```

### .env 파일 위치

| 경로 | 추가된 키 |
|------|-----------|
| `3_LLM/.env` | `OLLAMA_MODEL`, `OLLAMA_BASE_URL`, `OLLAMA_EMB_MODEL` |
| `4_PromptEngineering/.env` | `OLLAMA_MODEL`, `OLLAMA_BASE_URL` |
| `5_RAG/.env` | `OLLAMA_MODEL`, `OLLAMA_BASE_URL`, `OLLAMA_EMB_MODEL` |
| `6_FineTuning/.env` | `OLLAMA_MODEL`, `OLLAMA_BASE_URL` |

---

## 3. 코드 변환 패턴

모든 변환은 아래 원칙을 따릅니다.

### 원칙
1. **원본 코드 보존** — 삭제하지 않고 주석 처리하여 팀원이 원본과 비교 학습 가능
2. **변수명 유지** — `llm`, `llm_gemini`, `embeddings` 등 기존 변수명을 그대로 사용하여 하위 셀 코드 무수정 동작
3. **환경 변수 사용** — 서버 주소·모델명을 `.env`에서 읽어 환경별 유연한 전환 가능
4. **상세 주석** — 각 파라미터의 의미와 원본 대응 관계를 한국어로 명시

### LLM 변환 패턴

```python
# ============================================================
# [원본 코드 - Claude가 폐쇄망 환경용으로 주석 처리함]
# ============================================================
# from langchain_openai import ChatOpenAI
# llm = ChatOpenAI(model='gpt-5-mini', temperature=0.3)

# ============================================================
# [변경 코드 - 폐쇄망 Ollama 서버 연결용] (Claude가 수정)
# ============================================================
import os
from langchain.chat_models import init_chat_model

OLLAMA_MODEL    = os.getenv("OLLAMA_MODEL",    "qwen2.5-14b-inst-q4-k-m-rocky")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://12.127.197.165:11434")

llm = init_chat_model(
    model=OLLAMA_MODEL,        # .env의 OLLAMA_MODEL
    model_provider="ollama",   # 로컬 Ollama 서버 백엔드
    base_url=OLLAMA_BASE_URL,  # .env의 OLLAMA_BASE_URL
)
```

### 임베딩 변환 패턴

```python
# ============================================================
# [원본 코드 - Claude가 폐쇄망 환경용으로 주석 처리함]
# ============================================================
# from langchain_openai import OpenAIEmbeddings
# embeddings = OpenAIEmbeddings(model='text-embedding-3-large', chunk_size=100)

# ============================================================
# [변경 코드 - 폐쇄망 Ollama 임베딩 서버 연결용] (Claude가 수정)
# ============================================================
import os
from langchain_ollama import OllamaEmbeddings

OLLAMA_EMB_MODEL = os.getenv("OLLAMA_EMB_MODEL", "nomic-embed-text")
OLLAMA_BASE_URL  = os.getenv("OLLAMA_BASE_URL",  "http://12.127.197.165:11434")

embeddings = OllamaEmbeddings(
    model=OLLAMA_EMB_MODEL,   # .env의 OLLAMA_EMB_MODEL
    base_url=OLLAMA_BASE_URL, # .env의 OLLAMA_BASE_URL
)
```

### OpenAI SDK 직접 사용 변환 패턴 (3_LLM 전용)

```python
# ============================================================
# [원본 코드 - Claude가 폐쇄망 환경용으로 주석 처리함]
# ============================================================
# import openai
# client = openai.OpenAI()

# ============================================================
# [변경 코드 - 폐쇄망 Ollama 서버 연결용] (Claude가 수정)
# Ollama는 OpenAI 호환 API를 제공하므로 SDK를 그대로 사용 가능
# ============================================================
import os, openai

OLLAMA_MODEL    = os.getenv("OLLAMA_MODEL",    "qwen2.5-14b-inst-q4-k-m-rocky")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://12.127.197.165:11434")

client = openai.OpenAI(
    base_url=f"{OLLAMA_BASE_URL}/v1",  # Ollama OpenAI 호환 엔드포인트
    api_key="ollama",                   # 인증 불필요, SDK 필수 항목
)
```

---

## 4. 변환된 파일 목록

### 4-1. 모듈 3 — LLM 연결

#### `3_LLM/[실습] LangChain으로 LLM 연결하기.ipynb`

| 셀 ID | 원본 | 변환 후 |
|-------|------|---------|
| `LFBuPupW3zze` | `ChatOllama(model='gpt-oss:20b', reasoning=True)` | `init_chat_model()` + `.env` 설정값 |
| `dien6-HPaJUO` | `OpenAIEmbeddings(model='text-embedding-3-large')` | `OllamaEmbeddings()` + `.env` 설정값 |

> 참고: 이 파일은 원래 `ChatOllama`를 사용 중이었으나, 모델명이 하드코딩되어 있었습니다.  
> `init_chat_model()` 방식으로 전환하여 `.env`에서 모델명을 읽도록 개선하였습니다.  
> 원본 `ChatOllama` 방식과 `init_chat_model` 방식의 차이를 주석으로 비교 설명하였습니다.

---

#### `3_LLM/[실습] OpenAI API 활용.ipynb`

| 셀 ID | 원본 | 변환 후 |
|-------|------|---------|
| `afecf897` | `openai.OpenAI()` | `openai.OpenAI(base_url=f"{OLLAMA_BASE_URL}/v1", api_key="ollama")` |

> Ollama 서버는 OpenAI API 호환 인터페이스(`/v1`)를 제공하므로  
> `client.chat.completions.create()` 등 OpenAI SDK 방식의 하위 셀 코드를 그대로 사용할 수 있습니다.  
> 단, `model=` 파라미터는 `OLLAMA_MODEL` 변수값으로 교체해야 합니다.

---

### 4-2. 모듈 4 — 프롬프트 엔지니어링

#### `4_PromptEngineering/[실습] LCEL을 이용한 다양한 체인.ipynb`

| 셀 ID | 원본 | 변환 후 |
|-------|------|---------|
| `UVlKfacsuYcU` | `ChatOpenAI(model='gpt-5-mini', temperature=1.0, max_tokens=8192)` | `init_chat_model()` (var: `llm`) |

---

#### `4_PromptEngineering/[실습] LangChain의 다양한 프롬프트 템플릿.ipynb`

| 셀 ID | 원본 | 변환 후 |
|-------|------|---------|
| `89b1573c` | `ChatOpenAI(gpt-5-mini)` + `ChatGoogleGenerativeAI(gemini-2.5-flash)` + `InMemoryRateLimiter` | `init_chat_model()` × 2 (var: `llm`, `llm_gemini`) |

> `rate_limiter`는 외부 API 요청 제한을 위한 설정으로, 로컬 Ollama 서버에서는 불필요하여 제거하였습니다.

---

#### `4_PromptEngineering/[실습] LangChain ReAct Agent.ipynb`

| 셀 ID | 원본 | 변환 후 |
|-------|------|---------|
| `66dba352-6a26-4ff2-8704-59e748b96146` | `ChatOpenAI` 2종 + `ChatGoogleGenerativeAI` 2종 + `InMemoryRateLimiter` | `init_chat_model()` × 4 |

**변환 변수 대응표:**

| 원본 변수 | 원본 모델 | 변환 후 |
|-----------|-----------|---------|
| `llm` | `gpt-5-mini` (추론 모델) | `init_chat_model(ollama)` |
| `llm_nonreasoning` | `gpt-4.1-mini` (비추론 모델) | `init_chat_model(ollama)` |
| `llm_gemini` | `gemini-2.5-flash` (Google 추론) | `init_chat_model(ollama)` |
| `llm_gemini_nonreasoning` | `gemini-2.0-flash` (Google 비추론) | `init_chat_model(ollama)` |

---

#### `4_PromptEngineering/[실습] LangChain Tool Call.ipynb`

| 셀 ID | 원본 | 변환 후 |
|-------|------|---------|
| `66dba352-6a26-4ff2-8704-59e748b96146` | 위 ReAct Agent와 동일한 4종 구성 | `init_chat_model()` × 4 |

---

#### `4_PromptEngineering/[실습] 보고서 작성 에이전트 만들기.ipynb`

| 셀 ID | 원본 | 변환 후 |
|-------|------|---------|
| `66dba352-6a26-4ff2-8704-59e748b96146` | 4종 LLM 구성 | `init_chat_model()` × 4 |

---

#### `4_PromptEngineering/[정답] LCEL을 이용한 다양한 체인.ipynb`

| 셀 ID | 원본 | 변환 후 |
|-------|------|---------|
| `UVlKfacsuYcU` | `ChatOpenAI(gpt-5-mini)` | `init_chat_model()` (var: `llm`) |

---

#### `4_PromptEngineering/[정답] LangChain의 다양한 프롬프트 템플릿.ipynb`

| 셀 ID | 원본 | 변환 후 |
|-------|------|---------|
| `89b1573c` | `ChatOpenAI` + `ChatGoogleGenerativeAI` + `rate_limiter` | `init_chat_model()` × 2 |

---

#### `4_PromptEngineering/[정답] LangChain ReAct Agent.ipynb`

| 셀 ID | 원본 | 변환 후 |
|-------|------|---------|
| `66dba352-6a26-4ff2-8704-59e748b96146` | 4종 LLM 구성 | `init_chat_model()` × 4 |

---

#### `4_PromptEngineering/[정답] LangChain Tool Call.ipynb`

| 셀 ID | 원본 | 변환 후 |
|-------|------|---------|
| `66dba352-6a26-4ff2-8704-59e748b96146` | 4종 LLM 구성 | `init_chat_model()` × 4 |

---

#### `4_PromptEngineering/[정답] 보고서 작성 에이전트 만들기.ipynb`

| 셀 ID | 원본 | 변환 후 |
|-------|------|---------|
| `66dba352-6a26-4ff2-8704-59e748b96146` | 4종 LLM 구성 | `init_chat_model()` × 4 |

---

#### `4_PromptEngineering/[정답] 문서 요약 시스템 만들기.ipynb`

| 변환 내용 | 원본 | 변환 후 |
|-----------|------|---------|
| LLM 초기화 셀 | `ChatOpenAI` + `ChatGoogleGenerativeAI` | `init_chat_model()` × 4 |

---

### 4-3. 모듈 5 — RAG

#### `5_RAG/[실습] LangChain RAG 어플리케이션 만들기.ipynb`

| 셀 ID | 원본 | 변환 후 |
|-------|------|---------|
| `LFBuPupW3zze` | `ChatOpenAI` 3종 (`gpt5`, `gpt41`, `sllm`) | `init_chat_model()` × 3 (변수명 유지) |
| `dien6-HPaJUO` | `OpenAIEmbeddings(text-embedding-3-large, chunk_size=100)` | `OllamaEmbeddings()` (변수명 `openai_embeddings` 유지) |

> `chunk_size=100`은 OpenAI API 동시 요청 수 제한 파라미터입니다.  
> Ollama는 자체 배치 처리를 하므로 해당 파라미터가 불필요합니다.

---

#### `5_RAG/[실습] Advanced RAG.ipynb`

| 셀 ID | 원본 | 변환 후 |
|-------|------|---------|
| `C5uYZQknXLDM` | `ChatOpenAI` 3종 + `OpenAIEmbeddings` | `init_chat_model()` × 3 + `OllamaEmbeddings()` |

**변환 변수 대응표:**

| 원본 변수 | 원본 모델 | 변환 후 |
|-----------|-----------|---------|
| `llm` | `gpt-4.1-mini` (temperature=0) | `init_chat_model(ollama)` |
| `sllm` | `gpt-4.1-nano` (temperature=0.7) | `init_chat_model(ollama)` |
| `reasoning_llm` | `gpt-5-mini` | `init_chat_model(ollama)` |
| `embeddings` | `text-embedding-3-large` | `OllamaEmbeddings(nomic-embed-text)` |

---

#### `5_RAG/[실습] Multimodal RAG.ipynb`

| 변환 내용 | 원본 | 변환 후 |
|-----------|------|---------|
| LLM 초기화 | `ChatOpenAI` | `init_chat_model()` (var: `llm`) |
| 임베딩 초기화 | `OpenAIEmbeddings` | `OllamaEmbeddings()` (var: `embeddings`) |

---

#### `5_RAG/[실습] RAG 파이프라인의 성능 평가하기.ipynb`

| 변환 대상 | 원본 | 변환 후 |
|-----------|------|---------|
| 일반 LLM | `ChatOpenAI` | `init_chat_model()` |
| 일반 임베딩 | `OpenAIEmbeddings` | `OllamaEmbeddings()` (var: `openai_embeddings`) |
| LLM + 임베딩 혼합 셀 | `ChatOpenAI` + `OpenAIEmbeddings` | `init_chat_model()` + `OllamaEmbeddings()` |
| RAGAS 평가 셀 | `LangchainLLMWrapper(ChatOpenAI("gpt-4.1"))` + `LangchainEmbeddingsWrapper(OpenAIEmbeddings)` | `LangchainLLMWrapper(init_chat_model(ollama))` + `LangchainEmbeddingsWrapper(OllamaEmbeddings)` |

> RAGAS 평가 라이브러리는 LangChain 래퍼(`LangchainLLMWrapper`, `LangchainEmbeddingsWrapper`)를 통해  
> Ollama 모델을 평가 LLM/임베딩으로 사용하도록 변환하였습니다.

---

#### `5_RAG/[실습] 랭체인의 Loader-Splitter 이해하기.ipynb`

| 변환 내용 | 원본 | 변환 후 |
|-----------|------|---------|
| 임베딩 초기화 (2개 셀) | `OpenAIEmbeddings` | `OllamaEmbeddings()` (var: `embeddings`) |

---

### 4-4. 모듈 6 — 파인튜닝

#### `6_FineTuning/[실습] LangChain으로 CPT 데이터 생성하기.ipynb`

| 셀 ID | 원본 | 변환 후 |
|-------|------|---------|
| `KpvZ4NCL09hH` | `from langchain_google_genai import ChatGoogleGenerativeAI` (import만 존재) | import 주석 처리 |
| `7MtttkhWS1Tg` | `ChatOpenAI(model="gpt-4.1", temperature=0)` + `InMemoryRateLimiter` | `init_chat_model()` (var: `llm`) |

---

#### `6_FineTuning/[실습] LangChain으로 Instruction 데이터 생성하기.ipynb`

| 셀 ID | 원본 | 변환 후 |
|-------|------|---------|
| `KpvZ4NCL09hH` | `from langchain_google_genai import ChatGoogleGenerativeAI` (import만 존재) | import 주석 처리 |
| `7MtttkhWS1Tg` | `ChatOpenAI(model="gpt-4.1", temperature=0)` | `init_chat_model()` (var: `llm`) |

---

#### `6_FineTuning/[실습]_LangChain으로_첫_체인_만들기.ipynb`

| 변환 내용 | 원본 | 변환 후 |
|-----------|------|---------|
| LLM 초기화 | `ChatOpenAI` + `ChatGoogleGenerativeAI` | `init_chat_model()` × 2 (var: `llm`, `llm_gemini`) |

---

## 5. 변환 대상에서 제외된 파일

아래 파일들은 외부 LLM API를 사용하지 않아 변환 대상에서 제외하였습니다.

| 모듈 | 파일 | 이유 |
|------|------|------|
| `1_Python` | 전체 5개 노트북 | Python 기초 실습, LLM 미사용 |
| `2_DataAnalysis` | 전체 5개 노트북 | NumPy/Pandas 실습, LLM 미사용 |
| `5_RAG` | `[실습] 임베딩 모델 이해하기.ipynb` | HuggingFace 로컬 모델만 사용 |
| `6_FineTuning` | LoRA, Instruction Tuning, CPT 학습 노트북 | HuggingFace Transformers 로컬 학습, LLM API 미사용 |

---

## 6. 라이브러리 의존성

변환 후 추가로 필요한 라이브러리입니다.

```bash
pip install langchain-ollama   # OllamaEmbeddings 사용 시
pip install langchain          # init_chat_model 사용 시 (langchain>=0.3)
```

> `langchain_community`의 `ChatOllama` 대신 `langchain_ollama` 패키지의 클래스를 사용합니다.  
> `langchain_ollama`는 Ollama 전용 최신 패키지로, 더 안정적인 연결을 제공합니다.

---

## 7. 임베딩 모델 사전 준비

RAG 실습을 위해 Ollama 서버에서 임베딩 모델을 미리 다운로드해야 합니다.

```bash
# Ollama 서버에서 실행 (서버 관리자에게 요청)
ollama pull nomic-embed-text
```

| 모델 | 용도 | 벡터 차원 | 특징 |
|------|------|-----------|------|
| `nomic-embed-text` | 문서 임베딩 (RAG) | 768 | 한국어 포함 다국어 지원 |

---

## 8. 환경별 전환 방법

폐쇄망 ↔ 인터넷 환경 전환 시 `.env` 파일만 수정하면 됩니다.

### 폐쇄망 (현재 설정)
```env
OLLAMA_MODEL="qwen2.5-14b-inst-q4-k-m-rocky"
OLLAMA_BASE_URL="http://12.127.197.165:11434"
OLLAMA_EMB_MODEL="nomic-embed-text"
```

### 인터넷 환경으로 되돌리기
각 노트북에서 주석 처리된 `[원본 코드]` 블록의 주석을 해제하고,  
`[변경 코드]` 블록을 주석 처리하면 됩니다.

---

## 9. 변환 통계

| 항목 | 수량 |
|------|------|
| 변환된 노트북 파일 수 | 21개 |
| 변환된 셀 수 (총계) | 약 35개 |
| .env 파일에 추가된 키 수 | 4개 파일 × 2~3개 키 |
| 원본 코드 보존 방식 | 주석 처리 (삭제 없음) |

---

## 10. 주의사항

1. **Tavily 검색 툴**: `4_PromptEngineering` 모듈의 에이전트 노트북에서 `tavily_search` 툴을 사용합니다.  
   폐쇄망에서는 외부 인터넷 검색이 불가하므로, Tavily 관련 셀은 별도로 내부 검색 API로 교체하거나 건너뛰어야 합니다.

2. **Tool Calling 지원 여부**: `qwen2.5-14b` 모델은 Tool Calling을 지원합니다.  
   단, 모델에 따라 Tool Calling 형식이 다를 수 있으므로 에이전트 동작 테스트를 권장합니다.

3. **RAGAS 평가**: `5_RAG/[실습] RAG 파이프라인의 성능 평가하기.ipynb`의 RAGAS 평가는  
   Ollama 모델의 출력 형식에 따라 일부 메트릭이 정상 동작하지 않을 수 있습니다.

4. **멀티모달 입력 제한**: `5_RAG/[실습] Multimodal RAG.ipynb`에서 이미지 입력이 필요한 경우,  
   사용하는 Ollama 모델이 멀티모달(Vision)을 지원하는지 확인이 필요합니다.

5. **모델 교체**: 다른 Ollama 모델을 사용하고 싶다면 `.env`의 `OLLAMA_MODEL` 값만 바꾸면 됩니다.  
   코드를 다시 수정할 필요가 없습니다.
