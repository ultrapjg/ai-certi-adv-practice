# ── Cell 3 ──────────────────────────────────────────────────
!pip install numpy pandas openai tiktoken -q

# ── Cell 5 ──────────────────────────────────────────────────
!pip show openai numpy
# 버전 확인하는 코드

# ── Cell 6 ──────────────────────────────────────────────────
# ============================================================
# [원본 코드 - Claude가 폐쇄망 환경용으로 주석 처리함]
# OpenAI/Google API를 사용하는 기존 코드입니다.
# 인터넷 접속 가능한 환경에서는 아래 주석을 해제하여 사용하세요.
# ============================================================
# # ============================================================
# # [원본 코드 - Claude가 폐쇄망 환경용으로 주석 처리함]
# # OpenAI/Google API를 사용하는 기존 코드입니다.
# # 인터넷 접속 가능한 환경에서는 아래 주석을 해제하여 사용하세요.
# # ============================================================
# # import openai
# # import os
# #
# # # OPENAI API KEY 설정
# # os.environ['OPENAI_API_KEY']="***OPENAI_KEY_REMOVED***"
# #
# # client = openai.OpenAI()
# #
# #
# # # API 키 검증하기
# # try: client.models.list(); print("OPENAI_API_KEY가 정상적으로 설정되어 있습니다.")
# # except: raise Exception(f"API 키가 유효하지 않습니다!")
# 
# 
# # ============================================================
# # [변경 코드 - 폐쇄망 Ollama 서버 연결용] (Claude가 수정)
# # Ollama 서버는 OpenAI API 호환 인터페이스를 제공합니다.
# # openai.OpenAI()에 base_url을 지정하면 기존 SDK 코드를 그대로 사용합니다.
# # client.chat.completions.create() 등 하위 셀 코드가 모두 동작합니다.
# # ============================================================
# import os
# import openai
# from dotenv import load_dotenv
# 
# load_dotenv(override=True)
# 
# # OLLAMA_MODEL     : 사용할 모델 이름  (예: qwen2.5-14b-inst-q4-k-m-rocky)
# # OLLAMA_BASE_URL  : Ollama 서버 주소  (예: http://12.127.197.165:11434)
# OLLAMA_MODEL    = os.getenv("OLLAMA_MODEL",    "qwen2.5-14b-inst-q4-k-m-rocky")
# OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://12.127.197.165:11434")
# 
# # Ollama OpenAI 호환 클라이언트
# # base_url : Ollama OpenAI 호환 엔드포인트 (/v1 경로 추가)
# # api_key  : Ollama는 인증 불필요, SDK 필수 항목이므로 임의 문자열 입력
# client = openai.OpenAI(
#     base_url=f"{OLLAMA_BASE_URL}/v1",  # Ollama OpenAI 호환 API 경로
#     api_key="ollama",                     # 인증 불필요, SDK 요구사항 충족용
# )
# 
# print(f"✅ Ollama OpenAI 호환 클라이언트 연결: {OLLAMA_BASE_URL}")
# print(f"   모델: {OLLAMA_MODEL}")
# print("   사용 예: client.chat.completions.create(model=OLLAMA_MODEL, ...)")
# 


# ============================================================
# [변경 코드 - 폐쇄망 Ollama 서버 연결용] (Claude가 수정)
# Ollama 서버는 OpenAI API 호환 인터페이스를 제공합니다.
# openai.OpenAI()에 base_url을 지정하면 기존 SDK 코드를 그대로 사용합니다.
# client.chat.completions.create() 등 하위 셀 코드가 모두 동작합니다.
# ============================================================
import os
import openai
from dotenv import load_dotenv

load_dotenv(override=True)

# OLLAMA_MODEL     : 사용할 모델 이름  (예: qwen2.5-14b-inst-q4-k-m-rocky)
# OLLAMA_BASE_URL  : Ollama 서버 주소  (예: http://12.127.197.165:11434)
OLLAMA_MODEL    = os.getenv("OLLAMA_MODEL",    "qwen2.5-14b-inst-q4-k-m-rocky")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://12.127.197.165:11434")

# Ollama OpenAI 호환 클라이언트
# base_url : Ollama OpenAI 호환 엔드포인트 (/v1 경로 추가)
# api_key  : Ollama는 인증 불필요, SDK 필수 항목이므로 임의 문자열 입력
client = openai.OpenAI(
    base_url=f"{OLLAMA_BASE_URL}/v1",  # Ollama OpenAI 호환 API 경로
    api_key="ollama",                     # 인증 불필요, SDK 요구사항 충족용
)

print(f"✅ Ollama OpenAI 호환 클라이언트 연결: {OLLAMA_BASE_URL}")
print(f"   모델: {OLLAMA_MODEL}")
print("   사용 예: client.chat.completions.create(model=OLLAMA_MODEL, ...)")


# ── Cell 10 ──────────────────────────────────────────────────
system_prompt = '당신은 모든 대화에 심드렁하게 대답합니다.'
question = 'GPT가 세상을 지배할까?'

messages = [
    {'role':'system', 'content': system_prompt},
    {'role':'user', 'content': question}
]

print(messages)

# ── Cell 12 ──────────────────────────────────────────────────
response = client.chat.completions.create(
    model="gpt-5-mini",
    messages = messages,
)
response

# ── Cell 14 ──────────────────────────────────────────────────
response.choices[0].message.content

# ── Cell 16 ──────────────────────────────────────────────────
response = client.chat.completions.create(
    model="gpt-5-mini",
    messages = messages,
    stream = True
)

for chunk in response:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end='')


# ── Cell 18 ──────────────────────────────────────────────────
messages = [
    {'role':'system', 'content' : '''당신은 모든 상황을 과장하여 표현합니다. 답변은 반말로 하세요.'''},
    {'role':'user', 'content':'오늘 회사 가기 싫어.'}
]
response = client.chat.completions.create(
    model = "gpt-4.1-mini",
    messages = messages,
)

print(response.choices[0].message.content)

# ── Cell 20 ──────────────────────────────────────────────────
response = client.chat.completions.create(
  model="gpt-4.1-mini",

  messages=[
    {"role": "system", "content": "당신은 메이저리그 야구 전문가입니다."},
    {"role": "user", "content": "2024년 월드 시리즈는 LA 다저스가 우승했대! 몇 년 만이지?"},
    {"role": "assistant", "content": "2024년 LA 다저스가 월드 시리즈에서 우승했다면, 이는 4년 만의 우승입니다."},
    {"role": "user", "content": "4년 전에도 우승했구나, 그 때 활약한 선수는 누구였어?"}
  ],

)
print(response.choices[0].message.content)

# ── Cell 22 ──────────────────────────────────────────────────
messages

# ── Cell 23 ──────────────────────────────────────────────────
response = client.chat.completions.create(
    model = "gpt-4.1-mini",
    messages = messages,
    temperature = 0,
    # temperature: 토큰별 확률을 보정 (0~2)
    # 기본값은 1로, 0에 가까울수록 정해진 답변을 수행

    max_completion_tokens = 512,

    n = 4  # 여러 개의 출력 가능 (기본값 1)

)
response

# ── Cell 25 ──────────────────────────────────────────────────
# 프롬프트 준비
messages = [
    {'role':'system', 'content':'당신은 건강한 식단과 식이의 전문가입니다.'},
    {'role':'user', 'content':'''건강한 아침 식사의 조합 예시를 짧게 3개 추천해 주세요.'''}
]

# ── Cell 26 ──────────────────────────────────────────────────
response = client.chat.completions.create(
    model = "gpt-4.1-mini",
    messages = messages,
    temperature =  0,
    max_completion_tokens = 500,

    seed= 2943
    # Seed가 같으면 유사한 샘플링, 

)
print(response.choices[0].message.content)

# ── Cell 27 ──────────────────────────────────────────────────
# 같은 코드로 두 번 실행하기 (살짝 달라짐)
response = client.chat.completions.create(
    model = "gpt-4.1-mini",
    messages = messages,
    temperature =  0,
    max_completion_tokens = 500,
    seed= 2943
)
print(response.choices[0].message.content)

# ── Cell 29 ──────────────────────────────────────────────────
response.usage
# accepted_prediction_tokens: 자동 완성 토큰
# audio_tokens : 음성 토큰
# reasoning_tokens : 추론 토큰
# cached_tokens : 이전 입력에서 캐시된 토큰 (비용 50% 할인)

# ── Cell 31 ──────────────────────────────────────────────────
import tiktoken
# 4.1 계열 모델은 아직 미지원
tokenizer_4o = tiktoken.encoding_for_model("gpt-4o")
tokenizer_4o

# ── Cell 32 ──────────────────────────────────────────────────
prompt = 'GPT 모델별 토크나이저를 확인하고, 프롬프트 토큰의 개수를 구할 수 있습니다.'
tokens = tokenizer_4o.encode(prompt)
print(tokens)
print('총 글자 수:',len(prompt))
print('총 토큰 수:',len(tokens))

# ── Cell 35 ──────────────────────────────────────────────────
# 음성 생성하기
import base64

response = client.chat.completions.create(
    model="gpt-4o-audio-preview",
    modalities=["text", "audio"],

    audio={"voice": "ash", "format": "mp3"},
    # alloy, ash, ballad, coral, echo, fable, nova, onyx, sage, shimmer

    messages = [
    {'role':'system', 'content' : '''당신은 전혀 공감하지 않으며, 상대를 불쾌하게 합니다. 답변은 짜증스러운 반말로 하세요.'''},
    {'role':'user', 'content':'오늘 회사 가기 싫어.'}
],
    temperature = 0.3,
    max_tokens=4096
)

mp3_bytes = base64.b64decode(response.choices[0].message.audio.data)

with open("speech.mp3", "wb") as f:
    f.write(mp3_bytes)

# ── Cell 36 ──────────────────────────────────────────────────
response.choices[0].message.audio.transcript

# ── Cell 38 ──────────────────────────────────────────────────
audio_path = "./speech.mp3"

def encode(path):
  with open(path, "rb") as input_file:
    return base64.b64encode(input_file.read()).decode('utf-8')

encoded_string = encode(audio_path)

# ── Cell 40 ──────────────────────────────────────────────────
response = client.chat.completions.create(
    model="gpt-4o-audio-preview",

    modalities=["text"],

    messages=[
        {'role':'system', 'content' : '''당신은 회사에 가기 싫은 직장인입니다.'''},

        {"role":'assistant',"content": '오늘 회사 가기 싫어.'},

        {"role": "user", "content": [
                {
                    "type": "input_audio",
                    "input_audio": {"data": encoded_string, "format": "mp3" }
                }]
        },
    ]
)

print(response.choices[0].message.content)

# ── Cell 42 ──────────────────────────────────────────────────
# 링크로 이미지 전달하기
image_url = '''https://cloud.google.com/static/vertex-ai/generative-ai/docs/multimodal/images/timetable.png?hl=ko'''

messages = [
    {"role": "user", "content": [
        {"type": "text",
                 "text": "이 그림을 자세히 묘사해 보세요."
        },

        {"type": "image_url",
                "image_url": {"url": image_url}
        },
    ]}

]

response = client.chat.completions.create(
    model = "gpt-5-mini",

    messages= messages,
    # max_tokens = 1024,
    # temperature = 0.2
)
print(response.choices[0].message.content)

response.usage


# ── Cell 43 ──────────────────────────────────────────────────
# 링크 이미지 파일로 저장하기
import requests

save_path = "image.png"

response = requests.get(image_url, stream=True)
response.raise_for_status()  # HTTPError 발생 시 예외 처리

with open(save_path, 'wb') as file:
    for chunk in response.iter_content(chunk_size=8192):
        file.write(chunk)

print(f"이미지가 '{save_path}'에 성공적으로 저장되었습니다.")

# ── Cell 44 ──────────────────────────────────────────────────
import base64

# 오디오 데이터 처리와 동일
def encode(path):
  with open(path, "rb") as input_file:
    return base64.b64encode(input_file.read()).decode('utf-8')

# 이미지 경로
image_path = "image.png"
base64_image = encode(image_path)

messages = [
    {"role": "user", "content": [
        {"type": "text",
                 "text": """이 이미지에 표시된 공항 보드에서 시간과 도시를 분석하고,
해당 도시의 맛있는 음식 하나와 짧은 한국어 설명을 포함하여 json 형식으로 표시해 주세요.
'time', 'city' , 'food', 'food_desc' 키를 사용하세요.
목록만 출력하세요."""
        },

        {"type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}
        },
    ]}
]


response = client.chat.completions.create(
    model="gpt-4.1-mini",
    messages= messages,
    max_tokens = 1024,
    temperature = 0.2
)

print(response.choices[0].message.content)

