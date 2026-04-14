# OpenAI API 활용 실습 — 프롬프트 모음

---

## 1. 기본 채팅 (Cell 10)

| 역할 | 내용 |
|------|------|
| system | 당신은 모든 대화에 심드렁하게 대답합니다. |
| user | GPT가 세상을 지배할까? |

---

## 2. 페르소나 — 과장 표현 (Cell 18)

| 역할 | 내용 |
|------|------|
| system | 당신은 모든 상황을 과장하여 표현합니다. 답변은 반말로 하세요. |
| user | 오늘 회사 가기 싫어. |

---

## 3. 멀티턴 대화 — 야구 전문가 (Cell 20)

| 역할 | 내용 |
|------|------|
| system | 당신은 메이저리그 야구 전문가입니다. |
| user | 2024년 월드 시리즈는 LA 다저스가 우승했대! 몇 년 만이지? |
| assistant | 2024년 LA 다저스가 월드 시리즈에서 우승했다면, 이는 4년 만의 우승입니다. |
| user | 4년 전에도 우승했구나, 그 때 활약한 선수는 누구였어? |

---

## 4. 파라미터 실습 — 건강 식단 (Cell 25 / 26 / 27)

| 역할 | 내용 |
|------|------|
| system | 당신은 건강한 식단과 식이의 전문가입니다. |
| user | 건강한 아침 식사의 조합 예시를 짧게 3개 추천해 주세요. |

> 사용 파라미터: `temperature=0`, `max_completion_tokens=500`, `seed=2943`

---

## 5. 오디오 생성 TTS (Cell 35)

| 역할 | 내용 |
|------|------|
| system | 당신은 전혀 공감하지 않으며, 상대를 불쾌하게 합니다. 답변은 짜증스러운 반말로 하세요. |
| user | 오늘 회사 가기 싫어. |

> 사용 파라미터: `modalities=["text","audio"]`, `audio={"voice":"ash","format":"mp3"}`, `temperature=0.3`

---

## 6. 오디오 입력 STT (Cell 40)

| 역할 | 내용 |
|------|------|
| system | 당신은 회사에 가기 싫은 직장인입니다. |
| assistant | 오늘 회사 가기 싫어. |
| user | `[mp3 오디오 파일 — base64 인코딩 입력]` |

---

## 7. 이미지 Vision — URL 방식 (Cell 42)

| 역할 | 내용 |
|------|------|
| user (text) | 이 그림을 자세히 묘사해 보세요. |
| user (image) | `https://cloud.google.com/static/vertex-ai/generative-ai/docs/multimodal/images/timetable.png?hl=ko` |

---

## 8. 이미지 Vision — base64 방식 + JSON 출력 (Cell 44)

| 역할 | 내용 |
|------|------|
| user (text) | 이 이미지에 표시된 공항 보드에서 시간과 도시를 분석하고, 해당 도시의 맛있는 음식 하나와 짧은 한국어 설명을 포함하여 json 형식으로 표시해 주세요. `'time'`, `'city'`, `'food'`, `'food_desc'` 키를 사용하세요. 목록만 출력하세요. |
| user (image) | `[image.png — base64 인코딩 입력]` |

> 사용 파라미터: `max_tokens=1024`, `temperature=0.2`
