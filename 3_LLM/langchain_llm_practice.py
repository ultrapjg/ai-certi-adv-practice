# ── Cell 2 ──────────────────────────────────────────────────
# LangChain + LLM
!pip install langchain-huggingface langchain langchain-openai langchain-community langchain-ollama langchain-google-generativeai
!pip install dotenv

# ── Cell 4 ──────────────────────────────────────────────────
import os
from dotenv import load_dotenv
# OPENAI_API_KEY, GOOGLE_API_KEY
load_dotenv(override=True)

# ── Cell 13 ──────────────────────────────────────────────────
# ============================================================
# [원본 코드 - Claude가 폐쇄망 환경용으로 주석 처리함]
# ChatOllama를 직접 사용하는 기존 코드입니다.
# 아래 주석을 해제하여 ChatOllama 직접 연결 방식과 비교해 보세요.
# ============================================================
# from langchain_ollama import ChatOllama
# llm = ChatOllama(model='gpt-oss:20b',    # Ollama 서버에 배포된 모델 이름
#                  temperature=0.1,         # 창의성 수치
#                  reasoning=True)          # 추론 모드 활성화 (추론 모델 전용)
#
# test = '안녕!!!!!'
# llm.invoke(test)


# ============================================================
# [변경 코드 - 폐쇄망 Ollama 서버 연결용] (Claude가 수정)
# init_chat_model()을 사용하면 model_provider만 바꿔도 다양한 백엔드(OpenAI,
# Ollama, Anthropic 등)로 전환할 수 있어 환경별 전환이 편리합니다.
# ChatOllama 방식과 init_chat_model 방식의 차이를 원본과 비교해 보세요.
# 서버 주소와 모델명은 .env 파일에서 불러옵니다.
# ============================================================
import os
from langchain.chat_models import init_chat_model

# .env에서 Ollama 설정값을 불러옵니다. (load_dotenv는 상위 셀에서 이미 실행됨)
# OLLAMA_MODEL     : 사용할 모델 이름  (예: qwen2.5-14b-inst-q4-k-m-rocky)
# OLLAMA_BASE_URL  : Ollama 서버 주소  (예: http://12.127.197.165:11434)
OLLAMA_MODEL    = os.getenv("OLLAMA_MODEL",    "qwen2.5-14b-inst-q4-k-m-rocky")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://12.127.197.165:11434")

# init_chat_model로 Ollama 서버에 연결 (도구 바인딩 없음)
# model_provider="ollama" : 로컬 Ollama 서버 백엔드를 사용하겠다는 선언
# base_url               : 사내 Ollama 서버 주소 (IP:PORT 형식)
llm = init_chat_model(
    model=OLLAMA_MODEL,        # .env의 OLLAMA_MODEL 값 사용
    model_provider="ollama",   # 백엔드: Ollama (로컬 LLM 서버)
    base_url=OLLAMA_BASE_URL,  # .env의 OLLAMA_BASE_URL 값 사용
)

test = '안녕!!!!!'
print(f"✅ Ollama LLM 연결 완료: {OLLAMA_MODEL} @ {OLLAMA_BASE_URL}")
llm.invoke(test)

# ── Cell 14 ──────────────────────────────────────────────────
test = 'ㅠㅠ'
for s in llm.stream(test):
    print(s.content, end='')

# ── Cell 18 ──────────────────────────────────────────────────
# ============================================================
# [원본 코드 - Claude가 폐쇄망 환경용으로 주석 처리함]
# OpenAI 임베딩 API를 사용하는 기존 코드입니다.
# 인터넷 접속 가능한 환경에서는 아래 주석을 해제하여 사용하세요.
# ============================================================
# from langchain_openai import OpenAIEmbeddings
# openai_embeddings = OpenAIEmbeddings(model='text-embedding-3-large')


# ============================================================
# [변경 코드 - 폐쇄망 Ollama 임베딩 서버 연결용] (Claude가 수정)
# 폐쇄망에서는 OpenAI 임베딩 API 접속 불가 → Ollama 임베딩 모델로 대체합니다.
# 기본 임베딩 모델: nomic-embed-text (한국어 포함 다국어 지원)
# 사용 전 서버에서 모델 다운로드 필요: ollama pull nomic-embed-text
# ============================================================
import os
from langchain_ollama import OllamaEmbeddings

# .env에서 Ollama 임베딩 설정값을 불러옵니다.
OLLAMA_EMB_MODEL = os.getenv("OLLAMA_EMB_MODEL", "nomic-embed-text")
OLLAMA_BASE_URL  = os.getenv("OLLAMA_BASE_URL",  "http://12.127.197.165:11434")

# OllamaEmbeddings: 원본의 OpenAIEmbeddings(text-embedding-3-large) 역할 대체
# 변수명을 openai_embeddings로 유지하여 하위 셀이 변경 없이 동작하도록 함
openai_embeddings = OllamaEmbeddings(
    model=OLLAMA_EMB_MODEL,   # .env의 OLLAMA_EMB_MODEL 값 사용
    base_url=OLLAMA_BASE_URL, # .env의 OLLAMA_BASE_URL 값 사용
)

print(f"✅ Ollama 임베딩 연결 완료: {OLLAMA_EMB_MODEL} @ {OLLAMA_BASE_URL}")

# ── Cell 21 ──────────────────────────────────────────────────
from sentence_transformers import SentenceTransformer
import torch

# HuggingFace 임베딩 주소 지정하기
# intfloat/multilingual-e5-small , baai/bge-m3, 등의 주소를 입력하여 지정
# GPU에 여유가 있다면 Qwen3 Embedding의 큰 사이즈 (4B, 8B)?

model_name = 'Qwen/Qwen3-Embedding-0.6B'
#실제 주소: https://huggingface.co/BAAI/bge-m3

# CPU 설정으로 모델 불러오기
emb_model = SentenceTransformer(model_name, device='cpu',model_kwargs={'torch_dtype':torch.bfloat16})

# 로컬 폴더에 모델 저장하기
emb_model.save('./embedding')

# 모델 메모리에서 삭제
del emb_model
import gc
gc.collect()

# ── Cell 23 ──────────────────────────────────────────────────
from langchain_huggingface import HuggingFaceEmbeddings
import torch

# 허깅페이스 포맷의 임베딩 모델 불러오기
open_embeddings = HuggingFaceEmbeddings(model_name= './embedding',
                                   model_kwargs={'device':'cuda', 'model_kwargs':{'torch_dtype':torch.bfloat16}})
                                                    # gpu 사용하기                               bfloat16

# GPU 로드된 것 확인
print('임베딩 모델 로드 완료!')

# ── Cell 25 ──────────────────────────────────────────────────
# Test
thinking = False
for s in llm.stream("도메인 특화 언어 모델이란 무엇입니까? 어떤 예시가 있나요?"):
    if s.additional_kwargs.get('reasoning_content'):
        if not thinking:
            print('<THINK> ', end='')
            thinking=True
        print(s.additional_kwargs['reasoning_content'], end='')
    else:
        if thinking:
            print('</THINK>\n\n', end='')
            thinking=False
        print(s.content,end='')

# ── Cell 27 ──────────────────────────────────────────────────
import requests
import os

def get_naver_news_links(query, num_links=100):
    """
    query와 num_links를 입력받아 네이버 검색 수행, 네이버 뉴스 URL의 기사만 수집
    """

    url = f"https://openapi.naver.com/v1/search/news.json?query={query}&display={num_links}&sort=sim"
    # 최대 100개의 결과를 표시

    client_id = os.getenv('NAVER_CLIENT_ID')
    client_secret = os.getenv('NAVER_CLIENT_SECRET')

    headers = {
        'X-Naver-Client-Id': client_id,
        'X-Naver-Client-Secret': client_secret
    }

    response = requests.get(url, headers=headers)
    result = response.json()

    # 특정 링크 형식만 필터링
    filtered_links = []
    for item in result['items']:
        link = item['link']
        if "n.news.naver.com/mnews/article/" in link:
            # 네이버 뉴스 스타일만 모으기
            filtered_links.append(link)

    # 결과 출력
    print(query, ':', len(filtered_links), 'Example:', filtered_links[0])
    # for link in filtered_links:
    #     print(link)

    return filtered_links

filtered_links = []
for topic in ['도메인 특화 언어모델', 'OpenAI', 'GPT', '구글', '가전제품', '넷플릭스']:
    filtered_links += get_naver_news_links(topic, 100)
print('Total Articles:', len(filtered_links))
print('Total Articles(Without Duplicate):',len(list(set(filtered_links))))
filtered_links = list(set(filtered_links))

# ── Cell 29 ──────────────────────────────────────────────────
# Jupyter 분산 처리를 위한 설정
import nest_asyncio

nest_asyncio.apply()

# ── Cell 30 ──────────────────────────────────────────────────
import bs4
from langchain_community.document_loaders import WebBaseLoader

async def get_news_documents(links):
    loader = WebBaseLoader(
        web_paths=links,
        bs_kwargs={'parse_only':bs4.SoupStrainer(class_=("newsct", "newsct-body"))},
                                # newsct, newsct-body만 추출 : 네이버 뉴스 포맷 HTML 요소

        requests_per_second = 10, # 1초에 10개 요청 보내기
        show_progress = True # 진행 상황 출력
    )
    # docs = loader.load() # 기본 코드
    # return docs

    docs = []

    async for doc in loader.alazy_load():
        # 순차적 로드 대신 비동기 처리
        docs.append(doc)
    return docs

docs = await get_news_documents(filtered_links)

# ── Cell 31 ──────────────────────────────────────────────────
from rich import print as rprint
rprint(docs[12])

# ── Cell 33 ──────────────────────────────────────────────────
import re

def preprocess(docs):
    noise_texts = [
        '''구독중 구독자 0 응원수 0 더보기''',
        '''쏠쏠정보 0 흥미진진 0 공감백배 0 분석탁월 0 후속강추 0''',
        '''댓글 본문 요약봇 본문 요약봇''',
        '''도움말 자동 추출 기술로 요약된 내용입니다. 요약 기술의 특성상 본문의 주요 내용이 제외될 수 있어, 전체 맥락을 이해하기 위해서는 기사 본문 전체보기를 권장합니다. 닫기''',
        '''텍스트 음성 변환 서비스 사용하기 성별 남성 여성 말하기 속도 느림 보통 빠름''',
        '''이동 통신망을 이용하여 음성을 재생하면 별도의 데이터 통화료가 부과될 수 있습니다. 본문듣기 시작''',
        '''닫기 글자 크기 변경하기 가1단계 작게 가2단계 보통 가3단계 크게 가4단계 아주크게 가5단계 최대크게 SNS 보내기 인쇄하기''',
        'PICK 안내 언론사가 주요기사로선정한 기사입니다. 언론사별 바로가기 닫기',
        '응원 닫기',
        '구독 구독중 구독자 0 응원수 0 ',

    ]

    def clean_text(doc):
        text = doc.page_content
        # 탭과 개행문자를 공백으로 변환
        text = text.replace('\t', ' ').replace('\n', ' ')

        # 연속된 공백을 하나로 치환
        text = re.sub(r'\s+', ' ', text).strip()

        # 여러 구분자를 한번에 처리
        split_markers = [
            '구독 해지되었습니다.',
            '구독 메인에서 바로 보는 언론사 편집 뉴스 지금 바로 구독해보세요!'
        ]


        for marker in split_markers:
            parts = text.split(marker)
            if len(parts) > 1:
                if marker == '구독 해지되었습니다.':
                    text = parts[1]  # 뒷부분 사용
                else:
                    text = parts[0]  # 앞부분 사용


        # 노이즈 텍스트 제거
        for noise in noise_texts:
            text = text.replace(noise, '')

        # 연속된 공백을 하나로 치환
        text = re.sub(r'\s+', ' ', text).strip()

        doc.page_content = text

        return doc


    preprocessed_docs = []
    for doc in docs:

        # 텍스트 정제
        doc= clean_text(doc)
        preprocessed_docs.append(doc)

    return preprocessed_docs

preprocessed_docs = preprocess(docs)

# ── Cell 34 ──────────────────────────────────────────────────
rprint(preprocessed_docs[12])

# ── Cell 36 ──────────────────────────────────────────────────
# 불러온 document 저장하기

import jsonlines
def save_docs_to_jsonl(documents, file_path):
    with jsonlines.open(file_path, mode="w") as writer:
        for doc in documents:
            writer.write(doc.model_dump())
save_docs_to_jsonl(preprocessed_docs, "docs.jsonl")

# jsonl 파일 불러오기
from langchain.schema import Document

def load_docs_from_jsonl(file_path):
    documents = []
    with jsonlines.open(file_path, mode="r") as reader:
        for doc in reader:
            documents.append(Document(**doc))
    return documents

# ── Cell 38 ──────────────────────────────────────────────────
preprocessed_docs = load_docs_from_jsonl("eval.jsonl")

# ── Cell 39 ──────────────────────────────────────────────────
preprocessed_docs[2]

# ── Cell 42 ──────────────────────────────────────────────────
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain import hub

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
# 0~1000, 800~1800, 1600~2600, ...
# 엔터, 공백, 쉼표 등의 구분자(delimiter)를 기준으로 최대한 청킹
chunks = text_splitter.split_documents(preprocessed_docs)
print(len(chunks))

# Top 5 검색이라면? --> 5 * 1000 = 5000 글자 Context

# ── Cell 44 ──────────────────────────────────────────────────
from langchain_chroma import Chroma
import uuid

Chroma().delete_collection() # (메모리에 저장하는 경우) 기존 데이터 삭제

uuidstr = str(uuid.uuid4())[0:6]
# 랜덤 식별자

# DB 구성하기
db = Chroma(embedding_function=openai_embeddings,
            persist_directory=f"./chroma_OpenAI_{uuidstr}",
            # 파일 시스템에 저장 (생략시 메모리에 저장)

            collection_name='Web', # 식별 이름

            collection_metadata={'hnsw:space':'l2'},
            # l2 메트릭 설정(기본값, cosine, mmr 로 변경 가능)
            )

# ── Cell 46 ──────────────────────────────────────────────────
from tqdm import tqdm

print(len(chunks))
# 300,000 토큰 제한

# 100개씩 추가
for i in tqdm(range(0, len(chunks), 100)):
    db.add_documents(chunks[i:min(i+100, len(chunks))])

# ── Cell 48 ──────────────────────────────────────────────────
# Top 5 Search(기본값은 4)
retriever = db.as_retriever(search_kwargs={'k':5})

# ── Cell 49 ──────────────────────────────────────────────────
retriever.invoke("도메인 특화 언어 모델")

# ── Cell 52 ──────────────────────────────────────────────────
from langchain.prompts import ChatPromptTemplate

# ── Cell 53 ──────────────────────────────────────────────────
prompt = ChatPromptTemplate([
    ("system", '''당신은 QA(Question-Answering)을 수행하는 Assistant입니다.
다음의 Context를 이용하여 Question에 답변하세요.
정확한 답변을 제공하세요.
만약 모든 Context를 다 확인해도 정보가 없다면,
"정보가 부족하여 답변할 수 없습니다."를 출력하세요.
Question과 무관한 내용이 들어 있을 수 있으므로 신중히 판단하세요.'''),
('human','''
---
Context: {context}
---
Question: {question}''')])
prompt.pretty_print()

# ── Cell 57 ──────────────────────────────────────────────────
from langchain.schema.runnable import RunnablePassthrough
from langchain.schema.output_parser import StrOutputParser


# retriever의 결과물은 List[Document] 이므로 이를 ---로 구분하는 함수
# metadata의 source를 보존하여 추가
def format_docs(docs):
    return " \n\n---\n\n ".join(['URL: '+ doc.metadata['source'] + '\nContent:' + doc.page_content for doc in docs])
    # join : 구분자를 기준으로 스트링 리스트를 하나의 스트링으로 연결


rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    # retriever : question을 받아서 context 검색: document 반환
    # format_docs : document 형태를 받아서 텍스트로 변환
    # RunnablePassthrough(): 체인의 입력을 그대로 저장
    | prompt
    | llm
    | StrOutputParser()
)

# ── Cell 58 ──────────────────────────────────────────────────
print(format_docs(retriever.invoke("알리바바의 언어 모델 이름은?")))

# ── Cell 59 ──────────────────────────────────────────────────
rag_chain.invoke("도메인 특화 언어 모델이란 무엇입니까? 어떤 예시가 있나요?")

# ── Cell 60 ──────────────────────────────────────────────────
rag_chain.invoke("인공지능의 최근 발전 방식은? 관련 링크도 보여주세요")

# ── Cell 61 ──────────────────────────────────────────────────
rag_chain.invoke("알리바바가 개발한 언어 모델 이름은?")

# ── Cell 64 ──────────────────────────────────────────────────
# assign : 결과를 받아서 새로운 인수 추가하고 원래 결과와 함께 전달

from langchain_core.runnables import RunnableParallel

rag_chain_from_docs = (
    prompt
    | llm
    | StrOutputParser()
)

rag_chain_with_source = RunnableParallel(
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
).assign(answer=rag_chain_from_docs)

rag_chain_with_source.invoke("인공지능의 최근 발전 방식은? 관련 링크도 보여주세요")

# retriever가 1번 실행됨
# retriever의 실행 결과를 rag_chain_from_docs 에 넘겨주기 때문에

# ── Cell 65 ──────────────────────────────────────────────────
# Runnable Quiz

runnable = RunnableParallel(
    passed=RunnablePassthrough(),
    extra=RunnablePassthrough.assign(mult=lambda x: x["num"] * 3),
    modified=lambda x: x["num"] + 1,
)

runnable.invoke({"num": 1})
# 결과 이해해보기!

# ── Cell 67 ──────────────────────────────────────────────────
uuidstr = str(uuid.uuid4())[0:6]

open_db = Chroma(embedding_function=open_embeddings, # qwen 3 emb 0.6b
                           persist_directory=f"./chroma_open_{uuidstr}", # 별도 폴더에 저장
                           collection_name='Web', # 식별 이름
                           collection_metadata={'hnsw:space':'l2'}
                           )

# 10개씩 추가
for i in tqdm(range(0, len(chunks), 10)):
    open_db.add_documents(chunks[i:min(i+10, len(chunks))])

# ── Cell 68 ──────────────────────────────────────────────────
open_retriever = open_db.as_retriever(search_kwargs={'k':5})

# ── Cell 69 ──────────────────────────────────────────────────
open_retriever.invoke("알리바바의 언어 모델은 무엇입니까?")

# ── Cell 70 ──────────────────────────────────────────────────
rag_chain_open = (
    {"context": open_retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# ── Cell 71 ──────────────────────────────────────────────────
rag_chain_from_docs = (
    prompt
    | llm
    | StrOutputParser()
)

rag_chain_with_source_open = RunnableParallel(
    {"context": open_retriever | format_docs, "question": RunnablePassthrough()}
).assign(answer=rag_chain_from_docs)

# ── Cell 72 ──────────────────────────────────────────────────
questions = ["도메인 특화 언어 모델이란 무엇입니까? 어떤 예시가 있나요?",
             "인공지능의 최근 발전 방식은? 관련 링크도 보여주세요",
             "알리바바의 언어 모델 이름은?"]

# ── Cell 73 ──────────────────────────────────────────────────
# Retriever 비교

result_open = open_retriever.batch(questions)

for i in range(3):
    print(f'Question: {questions[i]}')
    for j in result_open[i]:
        print('   ',j.page_content[0:50])

# ── Cell 74 ──────────────────────────────────────────────────
result_openai = retriever.batch(questions)
result_openai
for i in range(3):
    print(f'Question: {questions[i]}')
    for j in result_openai[i]:
        print('   ',j.page_content[0:50])

# ── Cell 75 ──────────────────────────────────────────────────
# 최종 결과 비교
print(rag_chain_open.batch(questions))

# ── Cell 76 ──────────────────────────────────────────────────
print(rag_chain.batch(questions))

# ── Cell 78 ──────────────────────────────────────────────────
import pandas as pd
df = pd.read_csv('./eval.csv')
eval_dataset = df.to_dict('list')
eval_dataset

# ── Cell 79 ──────────────────────────────────────────────────
questions, ground_truths = eval_dataset['questions'], eval_dataset['ground_truths']

# ── Cell 80 ──────────────────────────────────────────────────
for i in range(len(questions)):
    print(f'#{i}')
    print(f'Question: {questions[i]}\n')
    print(f'Ground Truth: {ground_truths[i]}\n')
    print('-----------')

# ── Cell 82 ──────────────────────────────────────────────────
dataset = []

for query,reference in zip(questions,ground_truths):

    relevant_docs = [doc.page_content for doc in retriever.invoke(query)]
    response = rag_chain.invoke(query)
    dataset.append(
        {
            "user_input":query,
            "retrieved_contexts":relevant_docs,
            "response":response,
            "reference":reference
        }
        # 질문, 검색결과, 답변, 정답(레퍼런스)
    )

# ── Cell 83 ──────────────────────────────────────────────────
from ragas import EvaluationDataset
evaluation_dataset = EvaluationDataset.from_list(dataset)
evaluation_dataset

# ── Cell 85 ──────────────────────────────────────────────────
from ragas import evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.metrics import LLMContextRecall, Faithfulness, FactualCorrectness
from ragas.metrics import BleuScore, SemanticSimilarity
from langchain_openai import ChatOpenAI

# https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/

# 평가자 LLM
evaluator_llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-4.1"))

# 평가자 Embedding
evaluator_embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings(model = 'text-embedding-3-large'))
semantic_scorer = SemanticSimilarity(embeddings = evaluator_embeddings)


result = evaluate(dataset=evaluation_dataset,
                  metrics=[BleuScore(), LLMContextRecall(), semantic_scorer, Faithfulness(), FactualCorrectness()],
                  llm=evaluator_llm,
                  embeddings = evaluator_embeddings
                  )
result

# ── Cell 86 ──────────────────────────────────────────────────
result.scores

# ── Cell 87 ──────────────────────────────────────────────────
result.to_pandas()

# ── Cell 88 ──────────────────────────────────────────────────
# dict로 변경하기(복잡..)
import ast

result_str = str(result)
result_dict = ast.literal_eval(result_str)
result_dict

# ── Cell 90 ──────────────────────────────────────────────────
MODEL_NAME='gemma3:12b'
# 'gpt-'를 통해 gpt-oss 이외의 OpenAI 모델 불러올 수 있음

TEMPERATURE=0
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 10
embedding_method = 'QWEN' # or 'QWEN'


# CSV 파일 경로 설정
csv_path = "experiments/experiment_log.csv"
os.makedirs("experiments", exist_ok=True)


def RAG_pipeline():

    emb_map = {'QWEN':open_embeddings, 'OPENAI':openai_embeddings}

    dataset = []

    if 'gpt' in MODEL_NAME:
        llm = ChatOpenAI(model=MODEL_NAME, temperature = TEMPERATURE)
    else:
        try: # Reasoning Model에 한해 Path 분리
            llm = ChatOllama(model=MODEL_NAME, temperature = TEMPERATURE, reasoning = True)
            llm.invoke("hello!")
        except:
            llm = ChatOllama(model=MODEL_NAME, temperature = TEMPERATURE)

    print('## LLM 세팅 완료')
    Chroma().delete_collection() # 메모리 기존 데이터 삭제

    preprocessed_docs = load_docs_from_jsonl("eval.jsonl")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    print('## DB 구성 중...')

    chunks = text_splitter.split_documents(preprocessed_docs)
    print(f'## Chunks 생성 완료... 총 {len(chunks)} 개 청크')
    db = Chroma(embedding_function=emb_map[embedding_method],
                collection_metadata={'hnsw:space':'l2'},
                )

    for i in tqdm(range(0, len(chunks), 10)):
        db.add_documents(chunks[i:min(i+10, len(chunks))])

    print('## DB 구성 완료...')

    retriever = db.as_retriever(search_kwargs={'k':TOP_K})

    rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser())

    for query,reference in tqdm(zip(questions,ground_truths)):

        relevant_docs = [doc.page_content for doc in retriever.invoke(query)]
        response = rag_chain.invoke(query)
        dataset.append(
            {
                "user_input":query,
                "retrieved_contexts":relevant_docs,
                "response":response,
                "reference":reference
            }
        )

    print('## 답변 생성 완료...')
    evaluation_dataset = EvaluationDataset.from_list(dataset)

    result = evaluate(dataset=evaluation_dataset,
                    metrics=[BleuScore(), LLMContextRecall(), semantic_scorer, Faithfulness(), FactualCorrectness()],
                    llm=evaluator_llm,
                    embeddings = evaluator_embeddings
                    )

    result_str = str(result)
    result_dict = ast.literal_eval(result_str)
    return result_dict

# ── Cell 92 ──────────────────────────────────────────────────
import csv
import datetime
import os

result = RAG_pipeline()

timestamp = datetime.datetime.now().isoformat()
row = {
    "timestamp": timestamp,
    "model_name": MODEL_NAME,
    "embedding_method": embedding_method,
    "temperature": TEMPERATURE,
    "chunk_size": CHUNK_SIZE,
    "chunk_overlap": CHUNK_OVERLAP,
    "top_k": TOP_K,
    **result
}

# 파일이 없으면 헤더 추가
write_header = not os.path.exists(csv_path)

with open(csv_path, "a", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=row.keys())
    if write_header:
        writer.writeheader()
    writer.writerow(row)

print(f"[{timestamp}] {MODEL_NAME} {embedding_method}| temp={TEMPERATURE}, chunk={CHUNK_SIZE}/{CHUNK_OVERLAP}, top_k={TOP_K} | results={result}")
