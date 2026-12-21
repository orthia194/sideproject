# 🚀 한국어 LLM 온프레미스 경량화 · 정렬(RLVR) · 추론 가속 · Agentic RAG 풀 파이프라인

> **프로젝트 한 줄 요약**: `Qwen2.5-7B-Instruct`를 **Width-Only 구조적 프루닝(`5.15B`) → 2단계 KD → Model Soup → GRPO(RLVR) → 4-bit AWQ**로 경량화(1탄)하고, **초경량 Draft(`8L/12L` + `AdaSPEC`) & `EAGLE-3` 1-Layer Speculator**로 품질 손실 없이 **최대 `3.22배` 가속**(2탄)한 뒤, **`Qwen3-Embedding/Reranker` Hybrid RAG + 실시간 웹 검색 + 계산기 + `FastMCP` + Multi-turn GRPO**를 결합해 **단독 대비 `+56.9%p` 향상(`13.0% → 69.9%`)된 자율 리서치 에이전트**(3탄)까지 완주한 End-to-End LLM 시스템 프로젝트입니다.

* 🤗 **Hugging Face Hub (전 모델 & 데이터셋 Public 공개)**: [https://huggingface.co/orthia](https://huggingface.co/orthia)
* ⚙️ **타겟 배포 환경**: 로컬 `8GB VRAM` GPU (`vLLM 0.34.0`, `AWQ ~4.3GB`) 및 고효율 `BF16` 서빙 서버

![Series Overview](./assets/fig0_series_overview.png)

---

## 1. 전체 End-to-End 파이프라인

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
```

---

## 2. 디렉토리 및 상세 리포트 바로가기

| 디렉토리 | 프로젝트 단계 | 핵심 구현 내용 | 상세 보기 |
| :--- | :--- | :--- | :---: |
| **`20261129-7Bpruned`** | **1탄-A: 프루닝·KD·Soup·AWQ** | `3.66B` 실패 분석 후 `5.15B` Width-Only 피벗, 2단계 Full-Vocab KD, Model Soup(25:75), 7도메인 AWQ 4-bit | [폴더 바로가기](./20261129-7Bpruned) |
| **`20261205-GRPO`** | **1탄-B: GRPO(RLVR) 정렬** | `TRL GRPOTrainer` + `vLLM colocate`, 판사·거절·한자/반복 가드 보상 설계 및 Early Stopping | [폴더 바로가기](./20261205-GRPO) |
| **`20261206-SpeculativeDecoding`** | **2탄: 무손실 추론 가속** | BI 기반 `8L/12L` + `AdaSPEC` 범용 Draft 및 `EAGLE-3` 1-Layer(`32k d2t`, `TTT=3`), 850문항 무손실 검증 | [폴더 바로가기](./20261206-SpeculativeDecoding) |
| **`20261220-AgenticRAG`** | **3탄: MCP Agentic RAG** | `Qwen3-Embedding/Reranker` + `BM25(CSC)` Hybrid RAG, `FastMCP` 4종 도구, Multi-turn `SFT → GRPO V3` 및 풀 스택 합체 데모 | [폴더 바로가기](./20261220-AgenticRAG) |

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
*(※ 1탄 표는 `enforce_eager=True` 및 일부 `G4` 환경 기준이며, 2탄 표는 공정 비교를 위해 동일 `L4` GPU · `CUDA Graph ON` 환경에서 `Baseline`부터 재측정한 수치입니다. 실행 환경 및 커널·연산 순서 차이에 따른 미세 오차가 누적되어 최대 `±1.5%p` 변동이 발생할 수 있습니다.)*
| Target 모델 | 가속 구성 | **vs 7B 평균** | `B=1` TPS | `B=4` TPS | Acc / $\tau$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`5.15B-soup2575-AWQ`** | 단독 Baseline | 83.0% | 72.0 (`1.00x`) | 197.8 (`1.00x`) | - |
| | + `draft-8L-ko` (+FP8, `K=3`) | 83.2% | 142.8 (**1.98x**) | 398.6 (**2.02x**) | 65.97% / 2.98 |
| | + **`5.15b-eagle3-ko` (+FP8, `K=3`)** | **83.3%** | **156.8 (2.18x)** | **446.4 (2.26x)** | **71.38% / 3.14** |
| **`5.15B-grpo` (BF16)** | 단독 Baseline | 88.5% | 27.1 (`1.00x`) | 77.1 (`1.00x`) | - |
| | + `draft-12L-ko` (`K=5`) | 87.2% | 74.8 (**2.76x**) | 216.2 (**2.81x**) | 62.70% / 4.14 |
| | + **`5.15b-eagle3-ko` (+FP8, `K=5`)** | **87.1%** | **83.6 (3.09x)** | **248.3 (3.22x)** | 61.21% / 4.06 |

*(※ `G4` 20문항 교차 측정: `GRPO + 12L` `2.14x`, `AWQ + 8L FP8` `1.63x`, 원본 `Qwen2.5-7B + 12L` `1.98x`)*

### 3.3 [3탄] 한국어 Deep-Research / MCP Agentic RAG (`Zero-Leakage 269건`, `G4` GPU)
*(로컬 Hybrid RAG 검색기: `BM25(CSC) + Qwen3-Embedding-0.6B + Reranker` → **`Recall@1 98.6%`, `Recall@5 100.0%`**)*
![Part 3 Agentic RAG](./assets/fig3_part3_agentic_rag.png)

| 모델 | **Overall** | `single_hop` | `multi_hop` | `search_calc` | `pure_calc` | `abstain` | `no_tool` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_Base_NoTool` *(5.15B 단독)* | 13.0% | 5.7% | 5.8% | 3.3% | 20.0% | 17.5% | 100.0% |
| `2_Base_1TurnRAG` *(고정 1회)* | 61.0% | 90.0% | 49.3% | 46.7% | 33.3% | 85.0% | 0.0% |
| `V2_SFT` *(k=2, s=550)* | 68.0% | 88.6% | 46.4% | 48.3% | 73.3% | 85.0% | 100.0% |
| **🥇 `orthia/qwen2.5-5.15b-rag-agent` (`V3_GRPO`)** | **69.9%** | **88.6%** | **47.8%** | **55.0%** | **73.3%** | **85.0%** | **100.0%** |

> **풀 스택 통합 데모 (`V3_GRPO` + `EAGLE-3 FP8`)**: 실시간 `web_search` → `2026년 최저임금 10,320원` → `calculator` → **`1,816,320원 [출처: menrva.kr]`** 자율 완수, 순수 계산 **`0.21s` (`256 tok/s`)**, 일반 상식 도구 0회 **`0.26s` (`209 tok/s`)**.

---

## 4. 전체 공개 자산 목록 (`Hugging Face orthia`, All Public)

* **1탄 모델**: `qwen2.5-5.15b-pruned`, `kd-stage1/-AWQ`, `kd-stage2/-AWQ`, `soup2575/-AWQ`, `grpo/-AWQ`, `grpo-r2`
* **2탄 가속기**: `qwen2.5-5.15b-eagle3-ko`, `qwen2.5-draft-8L-ko`, `qwen2.5-draft-12L-ko`
* **3탄 에이전트**: `qwen2.5-5.15b-rag-agent` *(최종 챔피언)*, `qwen2.5-5.15b-rag-sft-v2`
* **공개 데이터셋**: `qwen2.5-3.66b-kd-ko-dataset-v2` (`52k`), `qwen2.5-5.15b-kd-stage2-dataset` (`20.5k`), `qwen2.5-5.15b-grpo-dataset` (`6.5k`), `qwen2.5-5.15b-grpo-r2-dataset` (`5.4k`), `qwen2.5-5.15b-sd-onpolicy-ko-26k` (`26k`), `ko-agent-rag-dataset` (`3.5k`)

---

## 5. 핵심 엔지니어링 트러블슈팅 요약

1. **프루닝 스윗스팟 발견 (1탄)**: Depth 동시 삭제(`3.66B`, `GSM8K 1.5%`) 실패 규명 → **28층 보존 Width-Only(`5.15B`)** 피벗으로 `57.0%` 달성 및 양자화 붕괴 `0%`.
2. **대형 어휘 KD 가속 & RL 안정화 (1탄)**: 유효 토큰 청크 `lm_head` + `group_by_length`로 **6배+ 가속(`30h → 4.55h`)**, `Reverse-KL` 붕괴 → `Symmetric JSD` 교정, Reward Hacking 가드 및 Early Stopping.
3. **AWQ Speculative Decoding 병목 돌파 (2탄)**: 기성 `24L`의 `1.027x` 정체 원인(`T_draft` > `T_verify`) 규명 → **BI `8L/12L` 다이어트 + `AdaSPEC`** (`1.63~2.76x`) 및 **`EAGLE-3` (`32k d2t`, `TTT=3`, `idx+1` 정합)**으로 **L4 `2.18~3.22x`** 돌파 & 850문항 무손실 입증.
4. **Agentic RAG 컨텍스트·보상 디버깅 (3탄)**: `BM25` **300배+ (`CSC`)** 가속, 합성 데이터 불량/복붙 누출 제거, **`top_k=4 → 2 (550자)`** 압축으로 전원 `+1.2~+4.8%p` 즉시 회복, `V1`의 `multi_hop` 조기 종료 편향과 `V2`의 `kl=0.001` 정체를 **`V3_GRPO`(`2편 필수 보상 + beta=0.02`)**로 완치해 **올-그린 `69.9%`** 달성.
