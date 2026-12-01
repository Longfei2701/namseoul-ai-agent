# 🏫 남서울대학교 엘림생활관 외국인 유학생 AI 한국 생활 & 기숙사 도우미

> **과목명:** 생성형AI활용프로그래밍 (기말 팀프로젝트 — 사회문제를 해결하는 AI 에이전트)  
> **주제:** 한국에 온 지 2주 된 외국인 유학생의 하루(아침·낮·저녁) 기숙사 및 한국 초기 생활 적응을 돕는 로컬 LLM 에이전트

---

## 1. 프로젝트 개요 및 사용자 시나리오

### 👤 가상 사용자 (Persona)
- **대상:** 한국에 온 지 **2주** 되어 남서울대학교 **엘림생활관(기숙사)**에 거주 중인, 한국어가 아직 서툰 외국인 유학생
- **반복되는 어려움:** 기숙사 조식·통금·세탁실 규칙, 쓰레기 분리배출, 교통카드 구매·충전 및 버스 하차 태그, 다이소 생활용품 구매, 성환역 이동 방법, 기숙사 외박 신청 및 교수님·사감 선생님께 연락하는 한국어 예절에서 매일 어려움을 겪습니다.

### 🕒 하루 시나리오 (아침 · 낮 · 저녁) 및 에이전트 개입 순간
| 시간대 | 유학생의 상황 및 반복되는 문제 | 에이전트의 개입 및 실행 동작 |
| :--- | :--- | :--- |
| **🌅 아침** | 기숙사에서 일어나 아침 식사(조식) 시간, 통금 시간, 세탁실 이용 시간 및 반입 금지 물품이 헷갈림 | **`search_campus_guide` (RAG)** 를 호출하여 엘림생활관 안내 문서에서 정확한 운영 시간과 생활 규칙을 쉬운 한국어로 안내 |
| **☀️ 낮** | 다이소 생활용품 구매, 교통카드 구매·충전(CU·GS25·역 충전기) 및 버스 환승 하차 태그, 쓰레기 분리배출, 성환역 가는 법을 몰라 당황함 | **`search_korea_life_tips` (도구 호출)** + **RAG** 를 연결하여 한국 초기 생활 5대 팁과 성환역 이동 방법을 핵심만 정리 |
| **🌙 저녁** | 주말 외박 신청 마감 시간(`22:00`)과 벌점 규정을 확인하고, 사감 선생님·교수님께 정중한 한국어로 연락하고 싶음 | **`dorm_and_korean_helper` (도구 호출)** 를 실행해 외박 신청 체크리스트와 한국 대학 예절에 맞는 **존댓말 메시지 템플릿**을 생성 |

---

## 2. 사용한 수업 기술 (총 3가지 기술 연결 + 로컬 LLM)

본 프로젝트는 수업에서 배운 기술 중 **3가지 기술(RAG + 도구 호출 + LangGraph)**을 로컬 LLM과 연결하여 구현하였습니다.

1. **로컬 LLM (Ollama — `ChatOllama`)**
   - 로컬 PC 및 Google Colab(T4 GPU)에서는 가벼운 `qwen2.5:3b` 모델을 기본 실행하며, 학교 GPU 서버에서는 `exaone3.5:7.8b` 또는 `qwen2.5:7b` 모델로 즉시 전환할 수 있습니다.
   - `temperature=0.1`, `repeat_penalty=1.15`, `num_predict`(128/512), `timeout=45.0` 설정으로 환각과 무한 생성 지연을 방지합니다.
2. **기술 1 — RAG (Retrieval-Augmented Generation)**
   - `data/campus_guide.txt`를 `RecursiveCharacterTextSplitter(chunk_size=450, chunk_overlap=80)`로 분할하고, 다국어 임베딩 모델(`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`)과 **FAISS** 벡터 스토어로 검색합니다 (`torch.cuda.is_available()`로 GPU/CPU 자동 감지).
3. **기술 2 — 도구 호출 (Tool Calling / Function Calling)**
   - `@tool` 데코레이터로 구현된 3종의 도구를 LLM에 바인딩(`llm.bind_tools`)하여 질문에 맞게 호출합니다:
     - `search_campus_guide`: 엘림생활관 규칙·교내 시설·성환역 이동 방법 RAG 검색 도구 (짧은 `"역에 가고 싶어요"` 질문 검색어 보강 포함)
     - `search_korea_life_tips`: 한국 초기 생활 5대 팁(쓰레기 분리배출, 교통카드 구매·충전 및 버스 환승, 학식·전자출결, 220V 콘센트·택배, 다이소 생활용품 구매) 조회 도구
     - `dorm_and_korean_helper`: 기숙사 외박 신청 마감(`22:00`) 체크리스트 및 사감실·교수님 연락용 정중한 한국어 메시지 작성 도구
4. **기술 3 — LangGraph (`StateGraph` 상태 기반 조건부 분기)**
   - 실행 흐름: `START → router_node → (Conditional Edges) → clarification_node 또는 campus_agent_node → END`
   - 사용자가 *"한국 처음이에요. 뭘 조심해야 해요?"*처럼 모호하게 질문하면 **`clarification_node`**로 분기해 6가지 주제(①~⑥)를 **사용자에게 먼저 되묻고**, 이어서 숫자(`1`~`6`)만 입력해도 `resolve_clarify_choice()`가 직전 대화 맥락을 이어받아 해당 주제를 안내합니다.

---

## 3. 프로젝트 폴더 구조

```text
namseoul-ai-agent/
├── App.py                  # 메인 애플리케이션 (Ollama + RAG + Tool Calling + LangGraph + Gradio)
├── colab_demo.ipynb        # Google Colab(T4 GPU) 원클릭 실행 노트북 (내 PC 설치 불필요)
├── requirements.txt        # 필수 파이썬 패키지 목록 (로컬 PC · GPU 서버 · Colab 공용)
├── .gitignore              # 캐시(.gradio, .vs) 및 환경변수(.env) 업로드 방지
├── README.md               # 프로젝트 소개 및 실행 가이드
└── data/
    └── campus_guide.txt    # 남서울대 엘림생활관 · 한국 생활 5대 팁 · 성환역 이동 RAG 원본 데이터
```

---

## 4. 실행 방법 (Google Colab 원클릭 실행 또는 로컬 PC · GPU 서버 실행)

### 방법 A: Google Colab에서 바로 실행하기 *(내 컴퓨터에 Ollama 설치 불필요 — 추천)*
별도로 내 PC에 Python이나 Ollama를 설치하지 않고 Google Colab의 무료 GPU에서 바로 실행할 수 있습니다.
1. [Google Colab](https://colab.research.google.com/)에 접속하여 **`파일(File) → 노트북 열기(Open notebook) → GitHub`** 탭에서 `Longfei2701/namseoul-ai-agent` 저장소의 **`colab_demo.ipynb`** 를 엽니다 (또는 본 저장소에서 `colab_demo.ipynb`를 직접 업로드).
2. 상단 메뉴 **`런타임(Runtime) → 런타임 유형 변경(Change runtime type) → T4 GPU`** 선택 후 저장합니다.
3. **`런타임(Runtime) → 모두 실행(Run all)`** 을 누르면 아래 3단계가 자동으로 진행됩니다:
   - **1단계:** Colab 서버에 Ollama 자동 설치 및 `qwen2.5:3b` 모델 다운로드
   - **2단계:** GitHub 저장소 클론 및 `requirements.txt` 자동 설치
   - **3단계:** `python App.py` 실행 → 출력되는 **`Running on public URL: https://xxxx.gradio.live`** 링크 클릭하여 브라우저에서 바로 시연

---

### 방법 B: 새로운 컴퓨터 또는 학교 GPU 서버에서 직접 실행하기
1. **프로젝트 다운로드 (GitHub 클론)**
   ```bash
   git clone https://github.com/Longfei2701/namseoul-ai-agent.git
   cd namseoul-ai-agent
   ```
2. **Python 3.10 이상 확인** *(Windows 설치 시 `Add python.exe to PATH` 체크 필수)*
   ```bash
   python --version
   ```
3. **Ollama 설치 및 로컬 LLM 모델 다운로드** (https://ollama.com/download)
   ```bash
   ollama pull qwen2.5:3b
   ```
   *(※ 학교 GPU 서버에서는 `ollama pull exaone3.5:7.8b` 또는 `ollama pull qwen2.5:7b`를 받은 뒤 `App.py` 상단의 `MODEL_NAME`을 변경해 사용할 수 있습니다.)*
4. **필수 파이썬 라이브러리 설치**
   ```bash
   pip install -r requirements.txt
   ```
5. **Gradio 웹 에이전트 실행** *(Linux·Colab은 대소문자를 구분하므로 반드시 **`App.py`** 로 입력)*
   ```bash
   python App.py
   ```
   - 브라우저에서 **`http://127.0.0.1:7860`** 또는 터미널에 출력되는 **`https://xxxx.gradio.live`** 공개 링크로 접속합니다.

---

## 5. 테스트 시나리오 (초급 유학생 말투: 정상 3종 · 예외 2종)

Gradio 채팅창에 아래 5개의 짧은 초급 한국어 질문을 입력하여 각 기능과 하단 로그(`🔧 LangGraph 실행 경로 & 호출 도구`)를 확인할 수 있습니다.

1. **🌅 [아침 — 기숙사 식사 & 통금 시간 (RAG)]**
   - **입력:** *"기숙사 아침 몇 시예요? 통금 시간은요?"*
   - **확인 동작:** `search_campus_guide` (RAG) 호출 → 조식(`07:30~09:00`), 통금(`01:00~05:00`) 안내.
2. **☀️ [낮 — 다이소 & 교통카드 (RAG + Life Tips 도구)]**
   - **입력:** *"다이소에서 뭐 사요? 교통카드 어디서 사요?"*
   - **확인 동작:** `search_campus_guide` + `search_korea_life_tips` 호출 → 다이소 추천 품목·위치(`성환1로 190`) 및 편의점(CU·GS25)·지하철역 충전기(현금 필요) 안내.
3. **🌙 [저녁 — 기숙사 외박 신청 & 사감 선생님 인사말 (RAG + 외박/예절 도구)]**
   - **입력:** *"기숙사 외박 신청 어떻게 해요? 사감 선생님께 뭐라고 말해요?"*
   - **확인 동작:** `search_campus_guide` + `dorm_and_korean_helper` 호출 → 당일 밤 `22:00` 마감 안내 및 존댓말 메시지 템플릿 제공.
4. **❓ [예외 1 — 모호한 질문 → 선택지 되묻기 및 번호 선택 (LangGraph)]**
   - **입력:** *"한국 처음이에요. 뭘 조심해야 해요?"* → 이어서 **`1`** 입력
   - **확인 동작:** `clarification_node`로 분기하여 6가지 선택지(①~⑥)를 되물은 뒤, **`1`** 입력 시 `resolve_clarify_choice()`를 통해 쓰레기 분리배출 안내 실행.
5. **🚫 [예외 2 — 문서에 없는 질문 → 환각 방지 사과]**
   - **입력:** *"기숙사에 수영장 있어요? 강아지 키워도 돼요?"*
   - **확인 동작:** 없는 정보를 지어내지 않고 *"현재 학교 및 기숙사 안내 문서에서 확인할 수 없습니다"*라고 정중히 안내.

---

## 6. 보안 · 윤리 · 비용 고려사항

- **개인정보 미수집:** 실제 개인정보를 수집하거나 저장하지 않으며, 사용자가 실수로 전화번호나 외국인등록번호 패턴을 입력하면 정규식(`sanitize_personal_info`)으로 즉시 `[개인정보 마스킹됨]` 처리합니다.
- **민감 분야(의료·법률) 배제 및 오작동 방지:** 의료(약 추천·진단) 및 출입국 법률 자문은 배제하고 안전한 캠퍼스·기숙사 생활 안내로 범위를 한정하였습니다. 모든 답변 하단에 실제 외박 및 행정 신청은 공식 학생포털에서 진행해야 한다는 안내 문구(`SAFETY_NOTICE`)를 고정 표시합니다.
- **비용 효율성:** 유료 외부 API 없이 로컬 Ollama LLM(`qwen2.5:3b` / `exaone3.5:7.8b`)과 오픈소스 임베딩·FAISS(및 무료 Google Colab T4 GPU)를 사용하여 API 호출 비용이 **0원**입니다.
