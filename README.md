# 🚀 한국어 LLM 경량화 · 정렬(RLVR) · 추론 가속 · Agentic RAG · 아키텍처 독립 검증

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-orthia-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/orthia)
![Base Model](https://img.shields.io/badge/Base-Qwen2.5--7B--Instruct-4F46E5)
![Target Env](https://img.shields.io/badge/Deploy-8GB%20VRAM%20(AWQ)-10B981)
![Series](https://img.shields.io/badge/Series-Part%201--4%20Complete-0EA5E9)

`Qwen2.5-7B-Instruct`를 온프레미스 `8GB VRAM` 환경에 맞춰 **경량화·정렬(1탄) → 무손실 추론 가속(2탄) → 자율 MCP Agentic RAG(3탄)**까지 End-to-End로 구축하고, 최신 논문 *Recurloop Transformer*를 자체 `5.15B` 백본에 이식해 **업사이클링 재현성과 한계를 독립 검증(4탄)**한 LLM 시스템 프로젝트입니다.

* 🤗 **Hugging Face Hub (전 모델 & 데이터셋 Public 공개)**: [https://huggingface.co/orthia](https://huggingface.co/orthia)
* ⚙️ **타겟 배포 환경**: 로컬 `8GB VRAM` GPU (`vLLM 0.34.0`, `AWQ ~4.3GB`) 및 `BF16` 서빙 서버 / 실험 환경 `L4 · G4 · A100 80GB`

### 한눈에 보는 핵심 성과

| 단계 | 핵심 주제 | 대표 결과 |
| :--- | :--- | :--- |
| **1탄** | **경량화 & 정렬 (RLVR)** | `7.62B → 5.15B` Width-Only 프루닝 · **`BF16 87.6%`** (`Ko-Judge 86.0%`, 7B 추월) / **`AWQ 84.5%`** (`~4.3GB`, 3B 추월) |
| **2탄** | **무손실 추론 가속** | `EAGLE-3` / `AdaSPEC` · **`5.15B-grpo` 최대 `3.22x`**, **`AWQ` 최대 `2.26x`** (`L4`, 850문항 무손실 검증) |
| **3탄** | **자율 MCP Agentic RAG** | Hybrid RAG (`Recall@5 100%`) + `FastMCP` + Multi-turn GRPO · **`13.0% → 69.9%` (`+56.9%p`)** |
| **4탄** | **Recurloop 업사이클링 검증** | `0.81% (41.76M)` 래퍼 독립 실증 · `Parallel KV 91~104%` & `MATH 87.5%` 선택성 재현 / Freeze 한계 규명 (`p=0.6875`) |

![Series Overview](./assets/fig0_series_overview.png)

> **목차**: [1. 전체 파이프라인](#1-전체-파이프라인-13탄--독립-검증-트랙-4탄) · [2. 디렉토리 및 노트](#2-디렉토리-및-리포트-바로가기) · [3. 정량 성과 요약](#3-시리즈-핵심-정량-성과-요약) · [4. 트러블슈팅 & 실패 분석](#4-핵심-엔지니어링-트러블슈팅-및-실패-분석) · [5. 공개 자산 목록](#5-전체-공개-자산-목록-hugging-face-orthia)

---

## 1. 전체 파이프라인 (1~3탄) & 독립 검증 트랙 (4탄)

```text
[1탄: 모델 경량화 & 정렬]
Qwen2.5-7B-Instruct (7.62B, 28L, FFN 18,944)
  ├── ① Width-Only Pruning (28층 보존, FFN 10,752) ──────────────────────▶ 5.15B-pruned
  ├── ② 2단계 KD (Stage1: 7B Forward KL → Stage2: 32B Symmetric JSD) ──▶ kd-stage1 / stage2
  ├── ③ Model Soup (25:75) + 7도메인 AWQ 4-bit (~4.3GB) ────────────────▶ 🏆 soup2575-AWQ (8GB 밸런스 1위, 84.5%)
  └── ④ GRPO (RLVR: 규칙 검증 보상 + Reward Hacking 방어) ────────────────▶ 🥇 5.15B-grpo (BF16 최고점, 87.6%)
                                                                             └── AWQ 4-bit ─▶ 🥈 grpo-AWQ (83.2%)

[2탄: 무손실 추론 가속 (Speculative Decoding)]
├── [Route 1: 범용 Standalone Draft] Qwen2.5-0.5B (24L) → BI 다이어트(8L/12L) + AdaSPEC (26k)
│     ├──▶ ⚡ draft-12L-ko (315.2M): 5.15B-grpo 2.14x(G4) / 2.76x(L4) | Qwen2.5-7B 1.98x(G4)
│     └──▶ ⚡ draft-8L-ko + FP8 (255.5M): soup2575-AWQ 1.63x(G4) / 1.98x(L4)
└── [Route 2: 5.15B 전용 1-Layer Speculator] EAGLE-3 (2·14·25층 직결 + 32k d2t + TTT=3)
      ├──▶ 🚀 5.15B-grpo + EAGLE-3: L4 3.09x(B=1) / 3.22x(B=4) — 4-bit AWQ 단독 속도 역전!
      └──▶ 🚀 soup2575-AWQ + EAGLE-3: L4 2.18x(B=1) / 2.26x(B=4) (Acc 71.4%, 품질 83.3%)

[3탄: 자율 한국어 Deep-Research / MCP Agentic RAG]
5.15B-grpo + FastMCP [local_search(BM25 CSC + Qwen3-Emb + Reranker) | open_doc | web_search | calculator]
  ├── ① Tool-Use SFT V2 (Assistant-Only Masking, 웹검색/거절/no_tool 교정) ──▶ rag-sft-v2 (68.0%)
  └── ② Multi-turn GRPO V3 (k=2, s=550, 2-hop 필수 보상, kl 스윗스팟) ──────▶ 🤖 rag-agent (69.9% 올-그린!)
        └── 1·2·3탄 풀 스택 합체: + EAGLE-3 FP8 (실시간 웹검색+계산, 순수계산 0.21s, 상식 0.26s)

[4탄: 최신 아키텍처 독립 검증 (Recurloop Transformer 업사이클링)]
5.15B-soup2575 (BF16, Frozen) + 0.81% 래퍼 (41.76M, FP32 Master Weights)
  ├── ① 아키텍처 이식: 2-Stream 가로 피드백(h_{t-1}→t) + Core 수직 루프(T=2) + Parallel KV
  └── ② SFT / On-Policy RFT / GRPO (Zero-init & Warm-Start) 독립 검증
        └──▶ 🔬 Parallel KV 효율·MATH 선택성 재현 / Freeze 소규모 업사이클링 한계 실증 (p=0.6875)
```

---

## 2. 디렉토리 및 리포트 바로가기

### A. 메인 실험 시리즈 (`1~4탄`)

| 디렉토리 | 단계 | 핵심 구현 내용 | 링크 |
| :--- | :--- | :--- | :---: |
| **`20261129-7Bpruned`** | **1탄-A: 프루닝·KD·Soup·AWQ** | `3.66B` 실패 분석 후 `5.15B` Width-Only 피벗, 2단계 Full-Vocab KD, Model Soup(25:75), 7도메인 AWQ 4-bit | [폴더 바로가기](./20261129-7Bpruned) |
| **`20261205-GRPO`** | **1탄-B: GRPO(RLVR) 정렬** | `TRL GRPOTrainer` + `vLLM colocate`, 판사·거절·한자/반복 가드 보상 설계 및 Early Stopping | [폴더 바로가기](./20261205-GRPO) |
| **`20261206-SpeculativeDecoding`** | **2탄: 무손실 추론 가속** | BI 기반 `8L/12L` + `AdaSPEC` 범용 Draft 및 `EAGLE-3` 1-Layer(`32k d2t`, `TTT=3`), 850문항 무손실 검증 | [폴더 바로가기](./20261206-SpeculativeDecoding) |
| **`20261220-AgenticRAG`** | **3탄: MCP Agentic RAG** | `Qwen3-Embedding/Reranker` + `BM25(CSC)` Hybrid RAG, `FastMCP` 4종 도구, Multi-turn `SFT → GRPO V3` 및 풀 스택 데모 | [폴더 바로가기](./20261220-AgenticRAG) |
| **`20261226-RecurloopTransformer`** | **4탄: Recurloop 업사이클링** | *Recurloop Transformer*(`arXiv:2612.03907`)의 `5.15B` Frozen 업사이클링 이식·Step 0 검증·SFT/RFT/GRPO 독립 실험 | [폴더 바로가기](./20261226-RecurloopTransformer) |

### B. 논문 리뷰 · 학습 노트 · 스크립트

| 파일 | 분류 | 설명 | 링크 |
| :--- | :--- | :--- | :---: |
| **`paper_20261223_Recurloop_Transformer.md`** | 논문 리뷰 | *Recurloop Transformer* 논문 요약 및 정리 (4탄 실험 사전 분석) | [문서 보기](./paper_20261223_Recurloop_Transformer.md) |
| **`paper_20261228_LarsAI_Debiasing.md`** | 논문 리뷰 | *LarsAI Debiasing* 논문 요약 및 정리 | [문서 보기](./paper_20261228_LarsAI_Debiasing.md) |
| **`LoRA.md`** | 학습 노트 | LoRA 파인튜닝 기법 개념 및 구조 정리 | [문서 보기](./LoRA.md) |
| **`make_portfolio_charts.py`** | 시각화 | 포트폴리오 요약 차트(`assets/fig*.png`) 생성 스크립트 | [코드 보기](./make_portfolio_charts.py) |

---

## 3. 시리즈 핵심 정량 성과 요약

### 3.1 [1탄] 경량 모델 품질 리더보드 (원본 7B 대비 보존율, Zero-Leakage)

![Part 1 Quality](./assets/fig1_part1_quality.png)

| 구분 | 모델명 (`Hugging Face`) | Ko-GSM8K | KMMLU | KoBEST-COPA | Ko-Judge | **vs 7B 평균** | 비고 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Teacher** | `Qwen/Qwen2.5-7B-Instruct` | 70.5% | 47.2% | 92.4% | 82.5% | **100.0%** | 원본 기준선 |
| **차세대 4B** | `Qwen/Qwen3-4B-Instruct-2507` | 66.5% | 44.4% | 89.6% | 82.0% | **96.2%** | 비교군 |
| **🥇 BF16 1위** | **`orthia/qwen2.5-5.15b-grpo`** | **62.0%** | 34.8% | **78.0%** | **86.0%** | **87.6%** | **Ko-Judge 7B & Qwen3-4B 추월** |
| **🏆 8GB 밸런스** | **`orthia/qwen2.5-5.15b-soup2575-AWQ`** | **57.0%** | **35.2%** | 76.4% | **82.5%** | **84.5%** | **T1~T4 4/4 올패스, Qwen2.5-3B 추월** |
| **공식 3B** | `Qwen/Qwen2.5-3B-Instruct` | 51.0% | 39.2% | 86.4% | 69.5% | **83.3%** | 비교군 |
| **🥈 8GB 판사/수리** | **`orthia/qwen2.5-5.15b-grpo-AWQ`** | **58.0%** | 31.6% | 74.0% | **85.5%** | **83.2%** | **4-bit에서도 Ko-Judge 7B 추월** |

### 3.2 [2탄] Speculative Decoding 무손실 가속 (`eval_one` 850문항, `L4` GPU)

![Part 2 Speedup](./assets/fig2_part2_speedup.png)

> ※ 1탄 표는 `enforce_eager=True` 및 일부 `G4` 환경 기준이며, 2탄 표는 공정 비교를 위해 동일 `L4` GPU · `CUDA Graph ON` 환경에서 `Baseline`부터 재측정한 수치입니다. 커널·연산 순서 차이에 따른 미세 오차 누적으로 최대 `±1.5%p` 변동이 발생할 수 있습니다.

| Target 모델 | 가속 구성 | **vs 7B 평균** | `B=1` TPS | `B=4` TPS | Acc / $\tau$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`5.15B-soup2575-AWQ`** | 단독 Baseline | 83.0% | 72.0 (`1.00x`) | 197.8 (`1.00x`) | - |
| | + `draft-8L-ko` (+FP8, `K=3`) | 83.2% | 142.8 (**1.98x**) | 398.6 (**2.02x**) | 65.97% / 2.98 |
| | + **`5.15b-eagle3-ko` (+FP8, `K=3`)** | **83.3%** | **156.8 (2.18x)** | **446.4 (2.26x)** | **71.38% / 3.14** |
| **`5.15B-grpo` (BF16)** | 단독 Baseline | 88.5% | 27.1 (`1.00x`) | 77.1 (`1.00x`) | - |
| | + `draft-12L-ko` (`K=5`) | 87.2% | 74.8 (**2.76x**) | 216.2 (**2.81x**) | 62.70% / 4.14 |
| | + **`5.15b-eagle3-ko` (+FP8, `K=5`)** | **87.1%** | **83.6 (3.09x)** | **248.3 (3.22x)** | 61.21% / 4.06 |

> ※ `G4` 20문항 교차 측정: `GRPO + 12L` **`2.14x`**, `AWQ + 8L FP8` **`1.63x`**, 원본 `Qwen2.5-7B + 12L` **`1.98x`**

### 3.3 [3탄] 한국어 Deep-Research / MCP Agentic RAG (`Zero-Leakage 269건`, `G4` GPU)

*(로컬 Hybrid RAG 검색기: `BM25(CSC) + Qwen3-Embedding-0.6B + Reranker` → **`Recall@1 98.6%`, `Recall@5 100.0%`**)*

![Part 3 Agentic RAG](./assets/fig3_part3_agentic_rag.png)

| 모델 | **Overall** | `single_hop` | `multi_hop` | `search_calc` | `pure_calc` | `abstain` | `no_tool` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_Base_NoTool` *(5.15B 단독)* | 13.0% | 5.7% | 5.8% | 3.3% | 20.0% | 17.5% | 100.0% |
| `2_Base_1TurnRAG` *(고정 1회)* | 61.0% | 90.0% | 49.3% | 46.7% | 33.3% | 85.0% | 0.0% |
| `V2_SFT` *(k=2, s=550)* | 68.0% | 88.6% | 46.4% | 48.3% | 73.3% | 85.0% | 100.0% |
| **🥇 `orthia/qwen2.5-5.15b-rag-agent` (`V3_GRPO`)** | **69.9%** | **88.6%** | **47.8%** | **55.0%** | **73.3%** | **85.0%** | **100.0%** |

> **풀 스택 통합 데모 (`V3_GRPO` + `EAGLE-3 FP8`)**: 실시간 `web_search` → `2026년 최저임금 10,320원` → `calculator` → **`1,816,320원 [출처: menrva.kr]`** 자율 완수 · 순수 계산 **`0.21s` (`256 tok/s`)** · 일반 상식 도구 0회 **`0.26s` (`209 tok/s`)**.

### 3.4 [4탄] `5.15B` Recurloop 업사이클링 독립 검증 (`arXiv:2612.03907`)

* **목표:** 외부 대형 교사 없이 자체 백본(`orthia/qwen2.5-5.15b-soup2575`, BF16 `5.149B`)을 동결하고 **신규 파라미터 `41.76M (0.81%)` FP32 Master Weights** 래퍼만 추가해 *Recurloop Transformer*(가로 피드백 + 수직 루프 `T=2` + Parallel KV) 효과가 업사이클링에서도 재현되는지 검증 *(Colab A100 High-RAM 80GB)*
* **한 줄 결론:** **`Parallel KV` 효율(`K=2`: `K=1` 대비 `91~104%` 속도)과 수리 추론 선택성(`MATH`에 이득 `87.5%` 집중)은 재현됐으나, Freeze `5.15B` 소규모 SFT/GRPO 업사이클링에서는 원본(`60.0%`)과 `5.15B-grpo`(`62.0%`)를 넘지 못했고 `K=2 vs K=1`의 유의미한 우위도 확인되지 않음(`McNemar p=0.6875`).** → 논문의 대규모 정확도 도약은 *전체 가중치 From-Scratch(`130B tokens`) 공조 학습*이 핵심 전제임을 실증.

#### 전체 실험 결과 (`Ko-GSM8K` 200문항, `eval_one.py` 동일 프롬프트·파서 기준)

| 단계 / 모델 | 조건 | `Ko-GSM8K` | `trunc` *(768)* | `avg_toks` | `tps` *(K=1 대비)* | 비고 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `Qwen2.5-7B-Instruct` *(1탄)* | 원본 | `70.50%` | — | — | — | 상한선 참고 |
| `5.15B-grpo` *(1탄)* | RLVR | `62.00%` | — | — | — | 기존 최고 |
| **`soup2575` BF16** | **기준선** | **`60.00%`** | **`3`** | `280.4` | — | AWQ 기준 `57.0%` |
| `1A_fp32_lam0` (`T=1`, K=1/2/3) | Step 1.5 SFT (`<<..>>` 포함) | `41.0 / 43.0 / 41.0%` | `30 / 19 / 23` | `235.4 / 204.6 / 215.4` | `118.0 / 107.9 (91.4%) / 97.8` | `MATH ΔCE=+0.0259` |
| `1C_fp32_lam0` (`T=2`, K=1/2/3) | Step 1.5 SFT (`<<..>>` 포함) | `41.5 / 38.5 / 40.0%` | `19 / 20 / 17` | `195.5 / 196.7 / 187.0` | `83.7 / 80.1 (95.7%) / 64.5` | `MATH ΔCE=+0.0012` |
| `s2_ctrl_lora` (`r=16`, `29.4M`) | Stage 2-A Clean RFT | `56.50%` | `1` | `274.3` | `303.5` | 동일 데이터 대조군 |
| `s2a_rec_t1_freeze` (`K=1/2/3`) | Stage 2-A Clean RFT | `55.0 / 55.0 / 56.0%` | `3 / 4 / 6` | `278.1 / 282.2 / 289.9` | `174.6 / 161.9 (92.7%) / 135.2` | `tanh(g_fb)=-0.1196` |
| `s2b_ctrl_lora_grpo` (`r=16`) | Stage 2-B GRPO (40 steps) | `59.00%` | `1` | `280.0` | `309.6` | `kl=0.0015`, `skip=60/160` |
| `s2b_rec_t1_grpo` (`K=1 / K=2`) | Stage 2-B Zero-init GRPO | `61.50% / 54.50%` | `4 / 5` | `290.2 / 285.7` | `175.6 / 171.8 (97.8%)` | `tanh(g_fb)=+0.0003` ⚠️ |
| **`s2c_warm_rec_grpo` (`K=1 / K=2`)** | **Stage 2-C Warm-Start GRPO (50 steps)** | **`54.00% / 55.00%`** | `9 / 6` | `304.1 / 305.1` | `101.0 / 105.2 (104.2%)` | **`McNemar p=0.6875`** |

> *Stage 2-C Paired 상세*: `exact_text_match=96/200`, `K=1만 맞음=2`, `K=2만 맞음=4`, `kl=0.0067`, `skip_q=95/200`, `tanh(g_fb): -0.1196 → -0.1180`, `s_pre: 0.0423 → 0.0418`, `s_res: 0.0274 → 0.0264`.

<details>
<summary><b>🔬 아키텍처 상세 · Step 0 단위 테스트(All PASS) · Tier 1 기준선 기록 펼치기</b></summary>

* **모델 선정:** `Qwen3.5-9B`(Gated DeltaNet 24L + Full 8L 하이브리드, ViT/MTP 포함)는 Recurrent State 분리·4층 블록 제약 때문에 후속 과제로 보류하고, 논문 수식과 1:1 매칭되는 **28층 순수 Dense `5.15B`(`soup2575`)** 선택
* **분할:** `Prelude (0..9, 10L)` / `Core (10..17, 8L)` / `Coda (18..27, 10L)`
* **입력 2-Stream (`Augmented`):** `b_t = [e_t, e_t + 0.3 · tanh(γ_fb) · s(e_t) · RMSNorm((U · h_{t-1}) ⊙ σ(G · RMSNorm(e_t)))]` (`U, G` 랜덤, `γ_fb=0` → Step 0 항등 + Step 1 live gradient)
* **Dynamic HC (`n=2`):** 매 Attn/FFN 서브레이어 래핑 (`H_pre=[0.5, 0.5]`, `H_post=[1, 1]`, `H_res=I_2`, `s_*=0`)
* **수직 루프 (`T=2`):** Parcae 채널 감쇠 `D_θ` + GLM-5.4식 잔차 게이트 `tanh(β_r)` (`β_r=0`)
* **Step 0 단위 테스트 (All PASS):** `Pass1/2 max diff = 0.00000`, `Loss diff = 0.000000`, `NaN = False`, `Future→Past / Cross-doc / Doc reset leak = 0.000000`, `Peak VRAM = 11.68 GB`
* **Parallel KV 등가성 (`K=3`):** `T=1` / `T=2` 모두 `top1_match = 100.0%`
* **Tier 1 기준선 및 평가 재현 기록:**
  * `soup2575` / `5.15B-grpo` CoT 없는 Direct 기준선: `Boxes upd 34.03% / 35.71%` (`2-3회: 7.28% / 8.61%`), `CRUXEval-O Direct 34.00% / 34.00%`
  * Step 1 `ctrl_lora`의 `CRUXEval-O = 0.50%`는 `padding_side='right'` 평가 버그로 확인·수정 완료
  * `Boxes-0` 오답 8건 전부 `'nothing'` 편향, `CRUXEval-O` 오답 중 따옴표 누락 포맷 드리프트 확인

</details>

#### 향후 방향 (4탄 후속 로드맵)
* **체급 교체보다 학습 방식이 핵심:** `Qwen2.5-3B/7B`로 크기만 바꿔도 Freeze + 소규모 SFT/GRPO에서는 이미 굳어진 `K=1` 회로를 꺾기 어려운 한계가 동일 → 핵심 변수는 *전체 가중치 공조 학습 여부*
* **원문 Recurloop(가로+세로) 본격 재현:** A100 80GB에서 전체 가중치를 열 수 있는 `0.5B~3B`급 Full-FT CPT 또는 `0.5B~1.5B`급 From-Scratch로 `Pass 1 → Pass 2` 공조 학습 진행 *(기존 `130B tokens` 원문 조건에 근접)*
* **실용 업사이클링 트랙:** Frozen에서도 `MATH CE -0.0820` 효과를 실측한 **`T=2` 수직 Core 루프(`β_r`) + Backbone LoRA/Full-FT (+ RLVR)**에 집중 *(가로 피드백 병합 시 Shortcut Competition 방지를 위해 `T=1` 선행 → `T=2` 순차 오픈)*
* **후속 아키텍처 확장:** `Qwen3.5-9B` 하이브리드 이식 시 `Parallel KV + Recurrent State(S, conv1d)` 병렬 캐싱 및 DeltaNet vs Recurloop 수평 피드백 중복·시너지 검증

---

## 4. 핵심 엔지니어링 트러블슈팅 및 실패 분석

### 1~3탄: 파이프라인 구축 & 최적화
1. **프루닝 스윗스팟 발견 (1탄):** Depth 동시 삭제(`3.66B`, `GSM8K 1.5%`) 실패 규명 → **28층 보존 Width-Only(`5.15B`)** 피벗으로 `57.0%` 달성 및 양자화 붕괴 `0%`.
2. **대형 어휘 KD 가속 & RL 안정화 (1탄):** 유효 토큰 청크 `lm_head` + `group_by_length`로 **6배+ 가속(`30h → 4.55h`)**, `Reverse-KL` 붕괴 → `Symmetric JSD` 교정, Reward Hacking 가드 및 Early Stopping.
3. **AWQ Speculative Decoding 병목 돌파 (2탄):** 기성 `24L`의 `1.027x` 정체 원인(`T_draft > T_verify`) 규명 → **BI `8L/12L` 다이어트 + `AdaSPEC`(`1.63~2.76x`)** 및 **`EAGLE-3`(`32k d2t`, `TTT=3`, `idx+1` 정합)**으로 **L4 `2.18~3.22x`** 돌파 & 850문항 무손실 입증.
4. **Agentic RAG 컨텍스트·보상 디버깅 (3탄):** `BM25` **300배+ (`CSC`)** 가속, 합성 데이터 불량/복붙 누출 제거, **`top_k=4 → 2 (550자)`** 압축으로 전원 `+1.2~+4.8%p` 즉시 회복, `V1`의 `multi_hop` 조기 종료 편향과 `V2`의 `kl=0.001` 정체를 **`V3_GRPO`(`2편 필수 보상 + beta=0.02`)**로 완치해 **올-그린 `69.9%`** 달성.

### 4탄: Recurloop 업사이클링 핵심 발견 & 실패 부검 (5가지)
1. **BF16 반올림 박제 버그:** `γ_fb`를 `bfloat16`으로 선언 시 `0.08` 근처 최소 눈금(`~4.9e-4`) 벽에 걸려 Step 250 이후 `-0.0877 / -0.0780`에 정지 → **FP32 Master Weights (`167MB`)**로 해결 (`ΔCE` 4배↑).
2. **도메인 선택성 & Shortcut Competition:** `1A (T=1)`에서 가로 피드백 이득의 **`87.5%`가 `MATH`에 집중** (`KO +0.0011` / `CODE +0.0026` / **`MATH +0.0259`**, `KO`의 `23.5×`). 단, `T=2` 수직 루프를 동시 가동한 `1C`에서는 수직 루프가 `MATH CE`를 `-0.0820` 선점하며 가로 `MATH ΔCE`가 `+0.0012`(**`22배↓`**)로 위축됨.
3. **CE vs Exact Match 괴리 (`60% → 43%`):** `kuotient/gsm8k-ko (train)`의 `<<계산>>` + `####` 초압축 번역투가 `soup2575`의 32B-KD 줄별 풀이를 덮어써 회귀 5/5 동일 패턴(누락·오산·무한반복) 유발 → On-Policy `vLLM pass@4` RFT(`2,943/4,000`, `<<..>>` 0%)로 `43% → 56%` 복구.
4. **On-Policy `CE=0.18` 역설:** 자기 생성 RFT는 Step 0 `MATH val CE = 0.1816`으로 이미 너무 쉬워서 `MATH ΔCE`가 `+0.0259 → +0.0005`(**`52배↓`**)로 소멸하고, `ctrl_lora (56.5%)`·`rec (55~56%)` 모두 원본(`60.0%`) 미달.
5. **GRPO 배선 저항 & Greedy 나비효과:**
   * **Zero-init 직결 (`s2b`):** 랜덤 `U` 노이즈로 `tanh(g_fb)`가 `+0.0003 (0.009%)`에 갇힘. 이 상태에서 `batch=32` 전체(`61.5 vs 54.5%`) vs `batch=16` 앞 64문항(`62.5 vs 67.2%`, `exact_match=31/64`)이 반대로 뒤집혀 미세 섭동에 의한 Greedy 나비효과 확인.
   * **Warm-Start (`s2c`):** 밸브가 열린 상태(`-0.1196`) + `kl_beta=0.005`에서도 `tanh(g_fb)`가 `-0.1180`으로 소폭 축소되고 `K=2 vs K=1`은 `4 vs 2 (p=0.6875)`로 유의차 없음.

---

## 5. 전체 공개 자산 목록 (`Hugging Face orthia`, All Public)

> 전체 허브 바로가기: **[https://huggingface.co/orthia](https://huggingface.co/orthia)**

| 분류 | 공개 모델 / 데이터셋 |
| :--- | :--- |
| **1탄 모델** | `qwen2.5-5.15b-pruned`, `kd-stage1/-AWQ`, `kd-stage2/-AWQ`, `soup2575/-AWQ`, `grpo/-AWQ`, `grpo-r2` |
| **2탄 가속기** | `qwen2.5-5.15b-eagle3-ko`, `qwen2.5-draft-8L-ko`, `qwen2.5-draft-12L-ko` |
| **3탄 에이전트** | `qwen2.5-5.15b-rag-agent` *(최종 챔피언)*, `qwen2.5-5.15b-rag-sft-v2` |
| **공개 데이터셋** | `qwen2.5-3.66b-kd-ko-dataset-v2` (`52k`), `qwen2.5-5.15b-kd-stage2-dataset` (`20.5k`), `qwen2.5-5.15b-grpo-dataset` (`6.5k`), `qwen2.5-5.15b-grpo-r2-dataset` (`5.4k`), `qwen2.5-5.15b-sd-onpolicy-ko-26k` (`26k`), `ko-agent-rag-dataset` (`3.5k`) |
