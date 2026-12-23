# [Paper Review] Recurloop Transformer: Superposition Across Depth and Tokens

* **논문 제목:** Recurloop Transformer: Superposition Across Depth and Tokens
* **저자:** Wenjun Feng, Yifei Shen et al. (ZGCAGI, Peking Univ, USTC)
* **공개일:** 2026년 12월 2일 (`arXiv:2612.03907`)
* **공식 리소스:** [Paper (arXiv)](https://arxiv.org) | [GitHub](https://github.com) | [Hugging Face](https://huggingface.co)

---

## 1. 한 줄 요약 (Core Thesis)
파라미터 크기를 무작정 키우지 않고 **수직(깊이) 루프**와 **수평(토큰 간) 루프**를 **비대칭 투스트림(Asymmetric Two-Stream)** 구조로 결합해 표현 충돌을 해결하고, **병렬 KV 캐싱**으로 속도 저하 없이 1.3B 체급만으로 `Qwen3.5-2B`를 능가한 효율적 트랜스포머 아키텍처.

---

## 2. 문제 정의 및 핵심 아키텍처

### 2.1 기존 루프 모델의 한계와 표현 충돌 (Representational Interference)
* **수직 루프 (Vertical Depth Loops):** 단일 토큰 내에서 레이어를 반복 정제하지만, 다음 토큰으로 넘어갈 때 정제된 은닉 상태를 폐기하는 비효율 존재.
* **수평 루프 (Horizontal Cross-Token Loops):** 이전 토큰의 최종 상태를 다음 토큰으로 전달하지만, 기존 **단일 잔차 스트림(Single-Stream)** 위에서 단순 결합할 경우 **현재 토큰의 고유 정체성(Token Identity)과 누적된 이전 문맥 이력(Carried History)이 충돌**하여 오히려 일반 루프 모델보다 성능 하락.

### 2.2 Recurloop의 3가지 핵심 해법
1. **비대칭 투스트림 멀티플렉싱 (Asymmetric Two-Stream Multiplexing)**
   * **Stream 0 (Pure/Clean Stream):** 이전 토큰 피드백을 받지 않고 현재 토큰 임베딩만 깨끗하게 보존하며 깊이 루프를 수행하는 기준 경로.
   * **Stream 1 (Mixed Stream):** 이전 토큰의 최종 상태를 게이트와 RMSNorm 재조정을 거쳐 받아들이는 문맥 누적(작업 메모리) 경로.
   * 각 레이어 블록 내부에서 **Dynamic Hyper-Connections(HC)**를 통해 두 스트림이 원본을 오염시키지 않으면서 필요한 정보만 동적으로 융합.
2. **7:1 주기적 멀티패스 학습 (Periodic Multi-Pass Schedule)**
   * 학습 스텝 8주기 중 **7번은 단일 패스(1-Pass)**로 기본 표현력을 빠르게 학습하고, **1번만 멀티패스(4-Pass)**로 심층 누적 추론을 집중 훈련하여 실제 학습 시간(Wall-clock time)을 대폭 단축.
3. **병렬 KV 캐싱 기반 전체 접두사 디코딩 (Parallel KV Caching)**
   * 추론 시 패스($k=1 \dots K$)별로 독립된 KV 캐시를 유지함으로써, 새 토큰 생성 시 $K$개의 패스를 순차적으로 기다리지 않고 **마치 `Batch Size = K`인 것처럼 병렬 동시 실행**.
   * 단일 패스 디코딩 속도의 **87%~93%**를 유지하면서 추론 성능을 **+7.6점** 향상.

---

## 3. 주요 실험 결과 요약
* **모델 체급 역전:** `Recurloop-1.3B`(130B 토큰 학습)가 10개 주요 태스크 평균 **55.65%**를 기록하며 파라미터가 더 큰 `Qwen3.5-2B-Base`(53.60%) 및 `Qwen3-1.7B-Base`(51.90%)를 추월.
* **상태 추적 및 암산 추론 극대화:** 중간 풀이 과정(CoT/Scratchpad) 없이 내부 루프만으로 변수 변화를 추적하는 **엔티티 상태 추적(Entity Tracking)**에서 동일 연산량 대비 약 **5배** 높은 정확도 달성.

---

## 4. 엔지니어링 인사이트 (Key Takeaways)
* **에이전트 메모리 아키텍처와의 구조적 유사성:**
  * AI 에이전트 시스템에서 원문 훼손을 막기 위해 **단기 기억(최근 대화)과 중·장기 기억(요약된 상태)의 저장소를 분리**하는 것과 마찬가지로, Recurloop은 모델 내부 엔진 레벨에서 `Stream 0(현재 입력)`과 `Stream 1(누적 상태)`을 분리하고 패스별 KV 캐시를 계층화하여 다층 작업 메모리(Multi-tier Working Memory)를 구현함.

---

## 5. 향후 실험 계획: Qwen3.5-9B 업사이클링 적용 전략
큰 선생 모델(27B/32B)을 쓰는 지식증류(KD) 대신, 완성형 모델인 **`Qwen3.5-9B` 단독**에 투스트림 루프 구조를 이식(Upcycling)하여 추론 깊이를 확장하는 실험 설계.

### 5.1 2단계 학습 파이프라인 (SFT → GRPO)
1. **Zero-Initialization:** 기존 `Qwen3.5-9B` 가중치는 `Stream 0`에 보존하고, 새로 추가한 `Stream 1` 연결 모듈과 피드백 게이트는 0에 가깝게 초기화하여 기존 지식 손실 방지.
2. **1단계 SFT (배선 개통):** 초기화된 새 통로가 열리지 않는 문제를 방지하기 위해, 상태 추적 및 다단계 논리 데이터로 **7:1 스케줄링 SFT**를 먼저 수행하여 `Stream 1` 활용 경로를 개통.
3. **2단계 GRPO (추론 심화):** SFT로 통로가 활성화된 이후, 검증 가능한 수학·코딩·판별 데이터로 **GRPO**를 결합해 다중 패스 추론 능력을 극대화.

### 5.2 하드웨어 및 OOM 방지 세팅 (Colab G4 / 96GB VRAM 기준)
* **파라미터 효율화:** 기존 9B 가중치는 동결(Freeze) 또는 경량 LoRA로 유지하고, 신규 `Hyper-Connections` 및 게이트 파라미터만 집중 학습하여 옵티마이저 메모리 절감.
* **메모리 최적화:** 멀티패스 역전파 시 활성화 메모리 폭발을 막기 위해 `Gradient Checkpointing` 필수 활성화 및 `BF16` 정밀도 사용.
* **점진적 확장:** 초기 안정성 검증은 `K=2`, 시퀀스 길이 `2,048`, PyTorch 내장 `SDPA` 백엔드로 시작 후 점진적으로 확장.
