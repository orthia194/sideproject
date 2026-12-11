# 🚀 한국어 LLM 온프레미스 경량화 · 정렬(RLVR) · 추론 가속 풀 파이프라인

> **프로젝트 한 줄 요약**: `Qwen2.5-7B-Instruct`를 **Width-Only 구조적 프루닝(`5.15B`) → 2단계 지식 증류(KD) → Model Soup → GRPO(RLVR) → 4-bit AWQ**로 경량화해 **로컬 `8GB VRAM` 구동 및 한국어 판사 성능 7B 추월(`86.0%`)**을 달성하고, 이어서 **BI 기반 한국어 전용 초경량 Draft(`8L`/`12L`) + `AdaSPEC` Speculative Decoding**으로 **품질 손실 없이 단일 추론 최대 `2.14배` 가속**을 구현한 End-to-End LLM 최적화 프로젝트입니다.

* 🤗 **Hugging Face Hub (공개 모델 & Zero-Leakage 데이터셋)**: [https://huggingface.co/orthia](https://huggingface.co/orthia)
* ⚙️ **타겟 배포 환경**: 로컬 `8GB VRAM` GPU (`vLLM 0.34.0`, `AWQ ~4.3GB`) 및 고효율 `BF16` 서빙 서버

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

[2탄: 추론 가속 (Speculative Decoding — Route 1 완료)]
Qwen2.5-0.5B (24L)
  ├── ① 어휘 호환 패딩 (151,936 → 152,064, 더미 로짓 억제)
  ├── ② Block Influence(BI) 기반 레이어 다이어트 (24L → 12L / 8L)
  └── ③ Dual-Teacher Online Full-Vocab KD + AdaSPEC 필터링 (26k On-Policy)
        ├──▶ ⚡ draft-12L-ko (315.2M): 5.15B-grpo (BF16) 기준 2.139x 가속 (135.2 → 289.2 tok/s)
        └──▶ ⚡ draft-8L-ko + FP8 (255.5M): soup2575-AWQ 기준 1.632x 가속 (290.0 → 473.2 tok/s)
```

---

## 2. 디렉토리 및 상세 리포트 바로가기

| 디렉토리 | 프로젝트 단계 | 핵심 구현 내용 | 상세 보기 |
| :--- | :--- | :--- | :---: |
| **`20261129-7Bpruned`** | **1탄-A: 프루닝·KD·Soup·AWQ** | `3.66B` 1차 실패 원인 규명 후 `5.15B` Width-Only 피벗, 2단계 Full-Vocab KD, Model Soup(25:75), 7도메인 AWQ 4-bit | [폴더 바로가기](./20261129-7Bpruned) |
| **`20261205-GRPO`** | **1탄-B: GRPO(RLVR) 정렬** | `TRL GRPOTrainer` + `vLLM colocate`, 판사 60자 근거·거절·한자/반복 가드 보상 설계 및 Early Stopping 최적화 | [폴더 바로가기](./20261205-GRPO) |
| **`20261206-SpeculativeDecoding`** | **2탄: 한국어 Draft 추론 가속** *(Route 1 완료, EAGLE-3 예정)* | 기성 `0.5B` AWQ 병목 규명, BI 기반 `8L/12L` 프루닝, Dual-Teacher + `AdaSPEC` 증류 및 `vLLM` CUDA Graph 실측 | [폴더 바로가기](./20261206-SpeculativeDecoding) |

---

## 3. 핵심 정량 성과 및 공개 자산 요약 (`vLLM 0.34.0`, Zero-Leakage 평가)

### 3.1 경량 모델 품질 리더보드 (원본 7B 대비 보존율)
*(평가셋: `Ko-GSM8K` 200문항, `KMMLU` 5과목 250문항, `KoBEST-COPA` 250문항, `Ko-Judge` Unseen 200문항 + 정성 `T1~T4`)*

| 구분 | 모델명 (`Hugging Face`) | Ko-GSM8K | KMMLU | KoBEST-COPA | Ko-Judge | **vs 7B 평균** | 비고 / 권장 용도 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Teacher** | `Qwen/Qwen2.5-7B-Instruct` | 70.5% | 47.2% | 92.4% | 82.5% | **100.0%** | 원본 기준선 |
| **차세대 4B** | `Qwen/Qwen3-4B-Instruct-2507` | 66.5% | 44.4% | 89.6% | 82.0% | **96.2%** | 참고 기준 모델 |
| **🥇 BF16 1위** | **`orthia/qwen2.5-5.15b-grpo`** | **62.0%** | 34.8% | **78.0%** | **86.0%** | **87.6%** | **Ko-Judge 원본 7B & Qwen3-4B 추월** |
| **🏆 8GB 밸런스** | **`orthia/qwen2.5-5.15b-soup2575-AWQ`** | **57.0%** | **35.2%** | 76.4% | **82.5%** | **84.5%** | **정성 T1~T4 4/4 유일 올패스, Qwen2.5-3B 추월** |
| **공식 3B** | `Qwen/Qwen2.5-3B-Instruct` | 51.0% | 39.2% | 86.4% | 69.5% | **83.3%** | 기성 소형 모델 비교군 |
| **🥈 8GB 판사/수리** | **`orthia/qwen2.5-5.15b-grpo-AWQ`** | **58.0%** | 31.6% | 74.0% | **85.5%** | **83.2%** | **4-bit 상태에서도 Ko-Judge 7B 추월** |
| **판사 3B** | `Unbabel/M-Prometheus-3B` | 46.0% | 33.2% | 78.4% | **86.0%** | **81.2%** | 판사 특화 모델 비교군 |

### 3.2 Speculative Decoding 단일 요청(`Batch=1`) 추론 가속 (`G4` GPU, `CUDA Graph ON`)

| Target 모델 | Draft 구성 | K | Baseline TPS | **Speculative TPS** | **가속 배수** | Acceptance ($\tau$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`5.15B-grpo` (BF16)** | **`orthia/qwen2.5-draft-12L-ko`** | **5** | 135.2 (`7.39ms`) | **289.2 (`3.46ms`)** | **2.139x** | 50.4% (`3.52/6`) |
| **`5.15B-soup2575-AWQ`** | **`orthia/qwen2.5-draft-8L-ko` (+FP8)** | **3** | 290.0 (`3.45ms`) | **473.2 (`2.11ms`)** | **1.632x** | 50.4% (`2.51/4`) |
| **`Qwen2.5-7B-Instruct`** | **`orthia/qwen2.5-draft-12L-ko`** | **5** | 92.4 (`10.82ms`) | **183.1 (`5.46ms`)** | **1.981x** | 34.6% (`2.73/6`) |

> **핵심 의의**: `5.15B-grpo (16-bit BF16)` + `12L Draft` 조합이 **`289.2 tok/s`**를 기록해, **16-bit 정밀도를 유지한 채 4-bit AWQ 단독 속도(`290.0 tok/s`)와 동급**에 도달했습니다.

### 3.3 공개 Zero-Leakage 한국어 데이터셋 (`Hugging Face`)

| 용도 | 데이터셋 저장소 (`orthia`) | 규모 | 핵심 구성 |
| :--- | :--- | :---: | :--- |
| **KD V2** | `orthia/qwen2.5-3.66b-kd-ko-dataset-v2` | **52,064건** | 비중복 공개 35k + 32B 합성(다문서 비교·거절 RAG, 단위환산/정액 조건 계산) + V1 리플레이 |
| **KD Stage 2** | `orthia/qwen2.5-5.15b-kd-stage2-dataset` | **20,500건** | 한국어 학술/교양(`GLAN-kr`), 거절 포함 독해(`klue-mrc`, `kobest`), 수리(`KOpen-platypus`) |
| **GRPO R1 / R2** | `orthia/qwen2.5-5.15b-grpo-dataset` 외 1종 | **6,500 / 5,400건** | 수리·판사·거절 독해·논리 추론용 Zero-Leakage RLVR 프롬프트 |
| **SD On-Policy** | `orthia/qwen2.5-5.15b-sd-onpolicy-ko-26k` | **~26,000건** | `soup2575` & `grpo` 직접 생성 한국어 일반·지식·독해·수리 CoT·판사 롤아웃 |

---

## 4. 주요 엔지니어링 트러블슈팅 하이라이트

1. **실패 기반 프루닝 피벗 (`3.66B → 5.15B`)**: Depth(`28→20층`) 동시 삭제 시 AWQ 4-bit에서 `Ko-GSM8K`가 `1.5%`로 붕괴함을 규명 → **28층 100% 보존 + Width-Only(`FFN 10,752`)**로 피벗해 `57.0%`(38배) 및 양자화 붕괴 `0%` 달성.
2. **대형 어휘(`152k`) Full-Vocab KD OOM & 속도 최적화**: 유효 `assistant` 토큰만 청크 + `lm_head` 통과로 VRAM 절감(`94.85 → ~64 GiB`), 얼린 `lm_head` FP32 캐스팅 제거 및 `group_by_length` 적용으로 학습 속도 **6배+ 단축(`30h → 4.55h`)**.
3. **손실 함수 및 RL 안정화**: On-Policy `Reverse-KL` 50스텝 내 루프 붕괴 → **`Symmetric JSD(beta=0.5)`** 교정. GRPO에서는 판사 60자 근거 조건·거절 추측 페널티·한자/반복 가드로 **Reward Hacking 차단** 및 R2 `KMMLU` 망각 포착 후 **R1 Early Stopping 확정**.
4. **Speculative Decoding AWQ 병목 돌파**: 기성 `0.5B(24L)`이 `5.15B-AWQ`에서 `1.027x`에 그친 원인(`24L` 5스텝 지연 `7.25ms` > 본체 `3.45ms` & `enforce_eager` 커널 오버헤드) 규명 → **BI 기반 `8L/12L` 다이어트 + `CUDA Graph ON` + `AdaSPEC` 토큰 필터링**으로 `1.63x ~ 2.14x` 돌파.
5. **평가 무결성 확보**: 채점기(`eval_one.py`)의 한글 조사 정규식 오류, `.upper()` 영문 관사 오탐 등 **파서 버그 6건 수정** 및 평가셋과 학습셋 완전 분리(**Zero-Leakage**).

---

## 5. 빠른 실행 예시 (`vLLM 0.34.0`)

```bash
# 로컬 8GB VRAM 기본 서빙
vllm serve orthia/qwen2.5-5.15b-soup2575-AWQ \
  --dtype auto --max-model-len 4096 --max-num-seqs 8 \
  --gpu-memory-utilization 0.82 --enforce-eager
```

```python
# Speculative Decoding 가속 서빙 (4-bit AWQ + 8L FP8 Draft)
from vllm import LLM

llm = LLM(
    model="orthia/qwen2.5-5.15b-soup2575-AWQ",
    speculative_config={
        "method": "draft_model",
        "model": "orthia/qwen2.5-draft-8L-ko",
        "quantization": "fp8",
        "num_speculative_tokens": 3,
    },
)
```
