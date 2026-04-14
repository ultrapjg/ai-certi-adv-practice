# LangChain으로 LLM 연결하기 — 프롬프트 모음

---

## 1. LLM 기본 호출 테스트 (Cell 13, 14)

| 입력 | 내용 |
|------|------|
| user | 안녕!!!!! |
| user | ㅠㅠ |

> `llm.invoke()` / `llm.stream()` 기본 동작 확인용

---

## 2. 스트리밍 + 추론(Reasoning) 테스트 (Cell 25)

| 입력 | 내용 |
|------|------|
| user | 도메인 특화 언어 모델이란 무엇입니까? 어떤 예시가 있나요? |

> `<THINK>...</THINK>` 추론 토큰 분리 출력 방식 확인

---

## 3. 네이버 뉴스 수집 토픽 (Cell 27)

| 검색 토픽 |
|-----------|
| 도메인 특화 언어모델 |
| OpenAI |
| GPT |
| 구글 |
| 가전제품 |
| 넷플릭스 |

---

## 4. 벡터 DB 검색 쿼리 (Cell 49, 58, 69)

| 쿼리 | 용도 |
|------|------|
| 도메인 특화 언어 모델 | OpenAI 임베딩 retriever 테스트 |
| 알리바바의 언어 모델 이름은? | retriever 텍스트 포맷 확인 |
| 알리바바의 언어 모델은 무엇입니까? | Qwen 임베딩 retriever 비교 |

---

## 5. RAG QA 프롬프트 템플릿 (Cell 53)

```
[System]
당신은 QA(Question-Answering)을 수행하는 Assistant입니다.
다음의 Context를 이용하여 Question에 답변하세요.
정확한 답변을 제공하세요.
만약 모든 Context를 다 확인해도 정보가 없다면,
"정보가 부족하여 답변할 수 없습니다."를 출력하세요.
Question과 무관한 내용이 들어 있을 수 있으므로 신중히 판단하세요.

[Human]
---
Context: {context}
---
Question: {question}
```

---

## 6. RAG 체인 실행 쿼리 (Cell 59~61, 64)

| 쿼리 | 셀 |
|------|----|
| 도메인 특화 언어 모델이란 무엇입니까? 어떤 예시가 있나요? | Cell 59 |
| 인공지능의 최근 발전 방식은? 관련 링크도 보여주세요 | Cell 60, 64 |
| 알리바바가 개발한 언어 모델 이름은? | Cell 61 |

---

## 7. 배치(Batch) 평가 쿼리 (Cell 72~76)

```python
questions = [
    "도메인 특화 언어 모델이란 무엇입니까? 어떤 예시가 있나요?",
    "인공지능의 최근 발전 방식은? 관련 링크도 보여주세요",
    "알리바바의 언어 모델 이름은?"
]
```

> OpenAI 임베딩 vs Qwen 임베딩 retriever 성능 비교에 사용

---

## 8. RAG 파이프라인 실험 설정 (Cell 90)

| 설정 항목 | 값 |
|----------|----|
| `MODEL_NAME` | `gemma3:12b` |
| `TEMPERATURE` | `0` |
| `CHUNK_SIZE` | `1000` |
| `CHUNK_OVERLAP` | `200` |
| `TOP_K` | `10` |
| `embedding_method` | `QWEN` |

> RAGAS 평가 지표: `BleuScore`, `LLMContextRecall`, `SemanticSimilarity`, `Faithfulness`, `FactualCorrectness`
