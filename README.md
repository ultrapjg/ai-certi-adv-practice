# AI 심화 실습 커리큘럼

> **Python 기초부터 LLM 파인튜닝까지** — 6단계 체계적 AI 학습 과정  
> 사내 폐쇄망 환경에서 **Ollama 로컬 서버**를 활용하여 실습합니다.

---

## 📌 개요

| 항목 | 내용 |
|------|------|
| 대상 | Python 기초 ~ AI 심화 학습자 |
| 언어 | Python 3.10+ |
| 실습 환경 | Jupyter Notebook / JupyterLab |
| LLM 환경 | 사내 Ollama 서버 (`qwen2.5-14b-inst-q4-k-m-rocky`) |
| 임베딩 환경 | 사내 Ollama 서버 (`nomic-embed-text`) |

---

## 🗂️ 전체 소스 구조

```
ai-certi-adv-practice/
│
├── 📁 1_Python/                          # 모듈 1: Python 기초
│   ├── [실습] Python 개발환경 설정하기.ipynb
│   ├── [실습] 변수, 자료형, 조건문, 반복문.ipynb
│   ├── [실습] 자료구조와 파일 입출력.ipynb
│   ├── [실습] 함수와 모듈.ipynb
│   ├── [실습] 클래스 이해하기.ipynb
│   ├── hello.py                          # Hello World 예제
│   ├── utils.py                          # 이메일 추출, 한글 파싱, 파일명 생성 유틸
│   └── temp_text_utils.py                # 한글 음절 수 계산, 숫자 추출 유틸
│
├── 📁 2_DataAnalysis/                    # 모듈 2: 데이터 분석
│   ├── [실습] Numpy와 행렬.ipynb
│   ├── [실습] Pandas 데이터 처리하기.ipynb
│   ├── [실습] 텍스트 전처리 핵심 기법.ipynb
│   ├── [실습] 텍스트 데이터 변환과 통계 분석.ipynb
│   ├── [실습] 텍스트 분석 시스템 만들기.ipynb
│   ├── news_data.json                    # 뉴스 샘플 데이터
│   ├── tech_corpus.json                  # 기술 문서 코퍼스
│   └── stopwords_ko.txt                  # 한국어 불용어 목록
│
├── 📁 3_LLM/                             # 모듈 3: LLM 연결
│   ├── [실습] LangChain으로 LLM 연결하기.ipynb
│   ├── [실습] OpenAI API 활용.ipynb
│   ├── news_sample.json / .csv           # 뉴스 샘플 데이터
│   ├── speech.mp3                        # Whisper 음성 인식 실습용
│   └── image.png                         # 멀티모달 실습용 이미지
│
├── 📁 4_PromptEngineering/               # 모듈 4: 프롬프트 엔지니어링
│   ├── [실습] LCEL을 이용한 다양한 체인.ipynb
│   ├── [실습] LangChain의 다양한 프롬프트 템플릿.ipynb
│   ├── [실습] LangChain Tool Call.ipynb
│   ├── [실습] LangChain ReAct Agent.ipynb
│   ├── [실습] 보고서 작성 에이전트 만들기.ipynb
│   ├── [정답] LCEL을 이용한 다양한 체인.ipynb       # ← 정답 파일
│   ├── [정답] LangChain의 다양한 프롬프트 템플릿.ipynb
│   ├── [정답] LangChain Tool Call.ipynb
│   ├── [정답] LangChain ReAct Agent.ipynb
│   ├── [정답] 문서 요약 시스템 만들기.ipynb
│   └── [정답] 보고서 작성 에이전트 만들기.ipynb
│
├── 📁 5_RAG/                             # 모듈 5: RAG (검색 증강 생성)
│   ├── [실습] 랭체인의 Loader-Splitter 이해하기.ipynb
│   ├── [실습] 임베딩 모델 이해하기.ipynb
│   ├── [실습] LangChain RAG 어플리케이션 만들기.ipynb
│   ├── [실습] Advanced RAG.ipynb
│   ├── [실습] Multimodal RAG.ipynb
│   ├── [실습] RAG 파이프라인의 성능 평가하기.ipynb
│   ├── docs.jsonl                        # RAG 실습용 문서 데이터
│   ├── courses.json                      # 강좌 데이터셋
│   ├── products.csv                      # 상품 데이터셋
│   ├── eval_dataset.csv                  # 평가 데이터셋
│   └── reports.zip                       # 멀티모달 RAG용 PDF 보고서
│
├── 📁 6_FineTuning/                      # 모듈 6: 파인튜닝
│   ├── [실습]_LangChain으로_첫_체인_만들기.ipynb
│   ├── [실습] LangChain으로 CPT 데이터 생성하기.ipynb
│   ├── [실습] LangChain으로 Instruction 데이터 생성하기.ipynb
│   ├── [실습] Instruction Tuning을 이용한 질의응답 가르치기.ipynb
│   ├── [실습] LoRA를 이용한 Fine Tuning.ipynb
│   ├── [실습]_Continuous_Pretraining을_이용한_도메인_지식_주입하기.ipynb
│   ├── medical_corpus.json               # 의료 도메인 학습 코퍼스
│   ├── medical_qa_data.json              # 의료 Q&A 데이터셋
│   ├── RAG_Data_full.csv                 # RAG 파인튜닝 데이터
│   └── disease_list.txt                  # 질병 목록
│
├── CLAUDE.md                             # Claude Code 개발 가이드
├── OLLAMA_MIGRATION.md                   # 폐쇄망 Ollama 전환 상세 내역
├── .gitignore                            # API 키(.env) 등 제외 설정
└── README.md                             # 이 파일
```

---

## 📚 모듈별 학습 내용

### Module 1 — Python 기초 `1_Python/`

Python을 처음 시작하는 단계로, 프로그래밍의 핵심 개념을 익힙니다.

#### 핵심 학습 내용

| 노트북 | 주요 개념 | 핵심 키워드 |
|--------|-----------|-------------|
| 개발환경 설정 | Jupyter, pip, 가상환경 | `conda`, `venv`, `!pip install` |
| 변수·자료형·조건문·반복문 | Python 기본 문법 | `int`, `str`, `list`, `if`, `for`, `while` |
| 자료구조와 파일 입출력 | 컬렉션 타입, 파일 처리 | `dict`, `set`, `tuple`, `open()`, `json` |
| 함수와 모듈 | 함수 정의, 모듈 활용 | `def`, `lambda`, `import`, `*args`, `**kwargs` |
| 클래스 이해하기 | 객체지향 프로그래밍 | `class`, `__init__`, 상속, 캡슐화 |

#### 실습 유틸 스크립트
```python
# utils.py — 주요 기능
extract_emails(text)          # 텍스트에서 이메일 주소 추출 (정규식)
parse_korean_text(text)       # 한글 텍스트 파싱 및 형태소 분석
generate_timestamped_filename(prefix)  # 타임스탬프 기반 파일명 생성

# temp_text_utils.py — 주요 기능
count_korean_syllables(text)  # 한글 음절 수 계산
extract_numbers(text)         # 텍스트에서 숫자 추출
```

---

### Module 2 — 데이터 분석 `2_DataAnalysis/`

AI 모델 입력 전처리에 필수적인 데이터 처리 및 분석 기술을 익힙니다.

#### 핵심 학습 내용

| 노트북 | 주요 개념 | 핵심 키워드 |
|--------|-----------|-------------|
| NumPy와 행렬 | 행렬 연산, 벡터화 | `ndarray`, `reshape`, `dot`, `broadcasting` |
| Pandas 데이터 처리 | 데이터프레임 조작 | `DataFrame`, `groupby`, `merge`, `pivot_table` |
| 텍스트 전처리 핵심 기법 | 자연어 정제 | 정규식, 불용어 제거, 토크나이징, 정규화 |
| 텍스트 데이터 변환과 통계 분석 | 수치화, 통계 | TF-IDF, 빈도 분석, 분포 시각화 |
| 텍스트 분석 시스템 만들기 | 종합 파이프라인 | 전처리 → 특징 추출 → 분석 → 시각화 |

#### 핵심 개념 정리
```
텍스트 전처리 파이프라인:
  원문 → 소문자화 → 특수문자 제거 → 불용어 제거 → 토크나이징 → 정규화

TF-IDF (Term Frequency-Inverse Document Frequency):
  - TF: 특정 문서에서 단어가 등장하는 빈도
  - IDF: 전체 문서에서 단어의 희소성
  - 단어의 중요도를 수치화하여 텍스트를 벡터로 변환
```

---

### Module 3 — LLM 연결 `3_LLM/`

LangChain과 OpenAI SDK를 활용해 LLM과 연결하고 다양한 형태의 입출력을 처리합니다.

#### 핵심 학습 내용

| 노트북 | 주요 개념 | 핵심 키워드 |
|--------|-----------|-------------|
| LangChain으로 LLM 연결하기 | LangChain 기본, RAG 평가 | `init_chat_model`, `OllamaEmbeddings`, `RAGAS` |
| OpenAI API 활용 | OpenAI SDK 직접 사용 | `client.chat.completions`, `Whisper`, `DALL-E` |

#### 핵심 개념 정리

```python
# LangChain 방식 — 다양한 LLM 백엔드 추상화
from langchain.chat_models import init_chat_model

llm = init_chat_model(
    model="qwen2.5-14b-inst-q4-k-m-rocky",
    model_provider="ollama",       # ollama / openai / anthropic 등 전환 가능
    base_url="http://서버주소:11434"
)

# OpenAI SDK 방식 — Ollama 호환 모드
import openai
client = openai.OpenAI(
    base_url="http://서버주소:11434/v1",   # Ollama OpenAI 호환 엔드포인트
    api_key="ollama"
)

# 음성 → 텍스트 (Whisper)
audio_file = open("speech.mp3", "rb")
transcript = client.audio.transcriptions.create(model="whisper-1", file=audio_file)

# 텍스트 → 이미지 (DALL-E)
image = client.images.generate(prompt="...", model="dall-e-3", size="1024x1024")
```

#### RAGAS를 활용한 RAG 평가 지표
| 지표 | 설명 |
|------|------|
| `BleuScore` | 생성 텍스트와 참조 텍스트의 n-gram 유사도 |
| `LLMContextRecall` | 컨텍스트가 정답을 얼마나 포함하는지 |
| `SemanticSimilarity` | 의미론적 유사도 (임베딩 기반) |
| `Faithfulness` | 생성 답변이 컨텍스트에 얼마나 충실한지 |
| `FactualCorrectness` | 사실 정확도 |

---

### Module 4 — 프롬프트 엔지니어링 `4_PromptEngineering/`

LangChain의 핵심 기능인 LCEL, 프롬프트 템플릿, Tool Calling, ReAct 에이전트를 실습합니다.

#### 핵심 학습 내용

| 노트북 | 주요 개념 | 핵심 키워드 |
|--------|-----------|-------------|
| LCEL 체인 | 파이프라인 구성 | `\|` 연산자, `RunnableParallel`, `RunnablePassthrough` |
| 프롬프트 템플릿 | 프롬프트 구조화 | `ChatPromptTemplate`, `FewShotPromptTemplate`, 멀티모달 |
| Tool Call | 도구 연동 | `@tool`, `bind_tools`, `ToolMessage`, Tool Schema |
| ReAct Agent | 자율 에이전트 | `create_react_agent`, Think-Act-Observe 루프 |
| 보고서 작성 에이전트 | 멀티 에이전트 | 검색 + 시각화 + 마크다운 저장, 토큰 트래킹 |

#### LCEL (LangChain Expression Language) 핵심 구조
```python
# 기본 체인: Prompt | LLM | Parser
chain = prompt | llm | StrOutputParser()
result = chain.invoke({"topic": "AI 트렌드"})

# 병렬 실행
parallel_chain = RunnableParallel(
    summary = summary_prompt | llm | StrOutputParser(),
    keywords = keyword_prompt | llm | JsonOutputParser()
)

# 이전 결과 통과 + 새 값 추가
chain = prompt | llm | StrOutputParser() | RunnablePassthrough.assign(
    translation = translation_prompt | llm | StrOutputParser()
)
```

#### Tool Calling 동작 원리
```
1. LLM에 Tool Schema(이름, 설명, 파라미터)를 프롬프트로 전달
2. LLM이 Tool 필요 여부 판단 → AIMessage(tool_calls=[...]) 반환
3. tool_calls 파싱 → 실제 Tool 실행 → ToolMessage 생성
4. HumanMessage + AIMessage + ToolMessage 전체를 LLM에 재전달
5. LLM이 Tool 결과를 바탕으로 최종 답변 생성
```

#### ReAct 에이전트 구조
```
Query → [LLM 판단] → Tool 필요?
                         ↓ Yes             ↓ No
                   [Tool 실행]        [최종 답변]
                         ↓
                   [결과 → LLM]
                         ↓
                   [다음 Tool 필요?] → 반복
```

#### 실습 Tool 목록
| Tool | 기능 |
|------|------|
| `tavily_search` | 인터넷 검색 (Tavily API) |
| `python_repl_tool` | Python 코드 실행 (PythonREPL) |
| `current_date` | 현재 날짜 반환 |
| `multiply` | 곱셈 연산 |
| `fetch_web` | 웹 페이지 전체 내용 가져오기 |
| `write_markdown` | 마크다운 파일 저장/추가 |

---

### Module 5 — RAG (검색 증강 생성) `5_RAG/`

문서를 벡터로 변환하고 검색하여 LLM의 답변 정확도를 높이는 RAG 파이프라인을 구축합니다.

#### 핵심 학습 내용

| 노트북 | 주요 개념 | 핵심 키워드 |
|--------|-----------|-------------|
| Loader-Splitter 이해하기 | 문서 로딩·분할 | `PyPDFLoader`, `WebBaseLoader`, `RecursiveCharacterTextSplitter` |
| 임베딩 모델 이해하기 | 벡터 변환 원리 | `OllamaEmbeddings`, 코사인 유사도, 벡터 공간 |
| RAG 어플리케이션 만들기 | 기본 RAG 파이프라인 | `FAISS`, `Chroma`, Retriever, RAG Chain |
| Advanced RAG | 고급 검색 기법 | `MultiQueryRetriever`, `BM25`, 앙상블, Cross-Encoder Reranking |
| Multimodal RAG | 이미지·PDF 처리 | `GPT-4 Vision`, PDF 이미지 추출, 멀티모달 임베딩 |
| RAG 성능 평가 | 정량 평가 | RAGAS, `Faithfulness`, `ContextRecall`, `SemanticSimilarity` |

#### 기본 RAG 파이프라인
```python
# 1. 문서 로드 & 분할
loader = PyPDFLoader("document.pdf")
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
docs = splitter.split_documents(loader.load())

# 2. 임베딩 & 벡터 저장
embeddings = OllamaEmbeddings(model="nomic-embed-text", base_url="...")
vectorstore = Chroma.from_documents(docs, embeddings)

# 3. Retriever → LLM → 답변
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)
answer = chain.invoke("질문을 입력하세요")
```

#### Advanced RAG 기법 비교
| 기법 | 설명 | 효과 |
|------|------|------|
| **MultiQueryRetriever** | LLM이 질문을 여러 관점으로 재작성 후 검색 | 검색 재현율 향상 |
| **BM25 + 벡터 앙상블** | 키워드 검색 + 의미 검색 결합 | 희소·밀집 검색의 장점 결합 |
| **Cross-Encoder Reranking** | `BAAI/bge-reranker-v2-m3`로 검색 결과 재정렬 | 정밀도 향상 |
| **Contextual Compression** | LLM이 검색 결과에서 핵심 내용만 압축 추출 | 노이즈 제거 |
| **Multimodal RAG** | 이미지·테이블 포함 PDF 처리 | 비정형 문서 처리 |

---

### Module 6 — 파인튜닝 `6_FineTuning/`

사전 학습 모델을 특정 도메인이나 태스크에 맞게 추가 학습시키는 기법을 실습합니다.

#### 핵심 학습 내용

| 노트북 | 주요 개념 | 핵심 키워드 |
|--------|-----------|-------------|
| LangChain으로 첫 체인 만들기 | 파인튜닝 개요 | LangChain 기초, 체인 구성 |
| CPT 데이터 생성 | 학습 데이터 구축 | `Continual Pre-Training`, 의료 코퍼스 생성 |
| Instruction 데이터 생성 | 지시 데이터 구축 | Instruction Tuning, Q&A 쌍 자동 생성 |
| Instruction Tuning 질의응답 | 태스크 학습 | `SFTTrainer`, `TrainingArguments`, 채팅 템플릿 |
| LoRA 파인튜닝 | 효율적 학습 | `LoraConfig`, `r`, `alpha`, `target_modules` |
| Continuous Pre-Training | 도메인 지식 주입 | CPT, 도메인 적응, 의료 언어 모델 |

#### 파인튜닝 기법 비교
| 기법 | 특징 | 장점 | 적합한 상황 |
|------|------|------|-------------|
| **Full Fine-Tuning** | 전체 파라미터 업데이트 | 최고 성능 | 충분한 GPU 메모리 |
| **LoRA** | 저랭크 행렬 삽입 | 메모리 효율적 | GPU 제한 환경 |
| **QLoRA** | LoRA + 4bit 양자화 | 초저메모리 | 소비자용 GPU |
| **Instruction Tuning** | 지시-응답 쌍 학습 | 지시 따르기 능력 향상 | 챗봇, 어시스턴트 |
| **CPT** | 도메인 텍스트 추가 학습 | 도메인 지식 주입 | 의료·법률 등 전문 분야 |

#### LoRA 핵심 파라미터
```python
from peft import LoraConfig

lora_config = LoraConfig(
    r=16,                    # 랭크: 낮을수록 파라미터 적음 (4~64 권장)
    lora_alpha=32,           # 스케일링 계수 (보통 r의 2배)
    target_modules=[         # LoRA를 적용할 레이어
        "q_proj", "v_proj",  # Attention Q, V 행렬
        "k_proj", "o_proj",  # Attention K, O 행렬
    ],
    lora_dropout=0.05,       # 과적합 방지
    bias="none",             # 바이어스 학습 여부
    task_type="CAUSAL_LM"    # 태스크 유형
)
```

#### 학습 데이터 생성 파이프라인 (LangChain 활용)
```
원문 코퍼스 (의료 문서)
    ↓
LangChain Chain (LLM 활용 자동 생성)
    ↓
CPT 데이터: {"text": "의료 전문 텍스트 ..."}
Instruction 데이터: {"instruction": "...", "input": "...", "output": "..."}
    ↓
JSON / JSONL 파일로 저장
    ↓
HuggingFace Trainer로 파인튜닝
```

---

## 🔧 환경 설정

### 1. Jupyter 실행
```bash
# 루트 디렉토리 또는 각 모듈 디렉토리에서 실행
jupyter notebook
# 또는
jupyter lab
```

### 2. 필수 라이브러리 설치
```bash
# 모듈 3~4
pip install langchain==0.3.27 langchain_community==0.3.27 langgraph==0.6.8
pip install langchain-openai langchain-ollama python-dotenv

# 모듈 4 (에이전트)
pip install langchain_tavily langchain_experimental koreanize_matplotlib

# 모듈 5 (RAG)
pip install langchain-ollama faiss-cpu chromadb ragas

# 모듈 6 (파인튜닝)
pip install transformers peft trl datasets accelerate bitsandbytes
```

### 3. 환경 변수 설정 (`.env` 파일)
각 모듈 디렉토리에 `.env` 파일을 생성하고 아래 값을 설정합니다.

```env
# 사내 Ollama 서버 설정
OLLAMA_MODEL="qwen2.5-14b-inst-q4-k-m-rocky"
OLLAMA_BASE_URL="http://12.127.197.165:11434"
OLLAMA_EMB_MODEL="nomic-embed-text"          # RAG 모듈 전용

# Tavily 검색 API (4_PromptEngineering 전용, 인터넷 접속 가능 환경)
TAVILY_API_KEY="your_tavily_api_key"
```

> ⚠️ `.env` 파일은 `.gitignore`에 등록되어 있어 Git에 커밋되지 않습니다.

### 4. Ollama 임베딩 모델 준비 (RAG 실습 전)
```bash
# Ollama 서버에서 실행 (서버 관리자 요청)
ollama pull nomic-embed-text
```

---

## 📖 노트북 사용 가이드

### `[실습]` vs `[정답]` 파일

| 구분 | 설명 | 사용 시점 |
|------|------|-----------|
| `[실습]` | 빈 셀 또는 TODO 주석이 있는 문제 파일 | 학습 중 직접 코드 작성 |
| `[정답]` | 완성된 코드가 담긴 정답 파일 | 풀이 확인 및 비교 학습 |

### Ollama 연결 코드 패턴

모든 노트북에서 LLM 초기화는 아래 구조를 따릅니다.

```python
import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv(override=True)

OLLAMA_MODEL    = os.getenv("OLLAMA_MODEL",    "qwen2.5-14b-inst-q4-k-m-rocky")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://12.127.197.165:11434")

llm = init_chat_model(
    model=OLLAMA_MODEL,
    model_provider="ollama",
    base_url=OLLAMA_BASE_URL,
)
```

---

## 🗺️ 학습 로드맵

```
[1단계] Python 기초          ✦ 변수·함수·클래스·파일I/O
    ↓
[2단계] 데이터 분석           ✦ NumPy·Pandas·텍스트 전처리
    ↓
[3단계] LLM 연결             ✦ LangChain·OpenAI SDK·음성·이미지
    ↓
[4단계] 프롬프트 엔지니어링    ✦ LCEL·Tool Call·ReAct Agent
    ↓
[5단계] RAG                  ✦ 임베딩·벡터 검색·Advanced RAG·평가
    ↓
[6단계] 파인튜닝              ✦ Instruction Tuning·LoRA·CPT
```

---

## 📋 폐쇄망 전환 내역

사내 폐쇄망 환경에서 OpenAI/Google Gemini 대신 **사내 Ollama 서버**를 사용하도록 모든 노트북이 변환되었습니다.

- 상세 내역: [`OLLAMA_MIGRATION.md`](./OLLAMA_MIGRATION.md)
- 변환 파일 수: **21개 노트북**
- 원본 코드: 주석으로 보존 (`[원본 코드 - Claude가 폐쇄망 환경용으로 주석 처리함]`)

---

## 🛠️ 주요 기술 스택

| 분야 | 라이브러리 |
|------|-----------|
| LLM 오케스트레이션 | `LangChain`, `LangGraph` |
| 로컬 LLM 서버 | `Ollama` (`qwen2.5-14b`) |
| 데이터 처리 | `Pandas`, `NumPy` |
| 벡터 저장소 | `FAISS`, `Chroma` |
| RAG 평가 | `RAGAS` |
| 파인튜닝 | `Transformers`, `PEFT`, `TRL` |
| 웹 검색 | `Tavily` |

---

<div align="center">

**문의 사항은 이슈로 등록해 주세요.**

</div>
