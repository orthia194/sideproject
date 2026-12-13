# ⚡ LLM 경량화·최적화 시리즈 2탄 완료: 한국어 특화 무손실 Speculative Decoding 가속

> **1탄 요약**: `Qwen2.5-7B-Instruct` → SwiGLU FFN Width-Only 프루닝(`5.15B`) + Full-Vocab KD + Model Soup + GRPO + AWQ  
> **2탄 목표**: 1탄에서 구축한 **`orthia/qwen2.5-5.15b-soup2575-AWQ`**(로컬 8GB 타겟) 및 **`orthia/qwen2.5-5.15b-grpo`** / **`Qwen2.5-7B-Instruct`**의 **벤치마크 품질 손실 없이** 단일·소배치(`Batch=1~4`) 추론 속도를 극대화하는 한국어 특화 Speculative Decoding 구축.

---

## 1. 공개 자산 목록 (Hugging Face `orthia`, All Public)

| 자산 유형 | Hugging Face Repo ID | 핵심 스펙 | 주 사용처 |
| :--- | :--- | :--- | :--- |
| **On-Policy 데이터셋** | `orthia/qwen2.5-5.15b-sd-onpolicy-ko-26k` | `5.15B-soup2575` & `grpo` 생성 ~26k | 한국어 SD 증류 공용 |
| **Route 1 (8층 Draft)** | `orthia/qwen2.5-draft-8L-ko` | `255.5M` (본체 `119.3M`), `vocab=152,064` | `5.15B-AWQ` 범용 초경량 |
| **Route 1 (12층 Draft)** | `orthia/qwen2.5-draft-12L-ko` | `315.2M` (본체 `178.9M`), `vocab=152,064` | `5.15B-BF16` & `Qwen2.5-7B` 범용 |
| **Route 2 (`EAGLE-3`)** | `orthia/qwen2.5-5.15b-eagle3-ko` | `1-Layer` (`317.5M` 학습), `32k d2t` | **`5.15B` 전용 최고속 가속기** |

---

## 2. 두 가지 아키텍처 접근법 비교

### Route 1: Standalone 초경량 한국어 Draft (`8L` / `12L`)
1. **어휘 호환 패딩 (`151,936 → 152,064`)**: `tie_word_embeddings=True` 유지, 기존 미사용 패딩 슬롯(`151,665..151,792`) 복사로 더미 토큰 logit 억제 (`실어휘 max 20.50 vs 더미 -0.72`).
2. **Block Influence(BI) 기반 레이어 다이어트 (`24L → 12L / 8L`)**: 한국어 256샘플 입출력 코사인 변화량 측정으로 핵심 층 보존 (`12L: [0..7, 15, 16, 22, 23]`, `8L: [0..4, 16, 22, 23]`).
   * G4 실측 Draft 1스텝 시간: `24L (1.45ms) → 12L (0.72ms) → 8L (0.49ms)`.
3. **Dual-Teacher Online Full-Vocab KD + `AdaSPEC` 2단계 증류**:
   * Stage 1 (`90% Forward KL + 10% CE`, `1.5 ep`) → Stage 2 (`AdaSPEC`: Ref 모델 기준 상위 25% 고난도 토큰 가중치 `0.1` 억제 + 75% 집중 `Forward KL`, `1.0 ep`).
   * 장점: `5.15B` 계열은 물론 학습하지 않은 원본 **`Qwen2.5-7B-Instruct`에도 즉시 적용 가능(1.98x)**.

### Route 2: `EAGLE-3` 1-Layer Speculator (`orthia/qwen2.5-5.15b-eagle3-ko`)
1. **Target 중간 은닉 상태 직결**: `5.15B (28L)`의 `(2, 14, 25)`층 은닉 상태를 `fc`로 결합해 1개 `LlamaDecoderLayer`(`28Q/4KV`, `FFN 10,752`)에 입력. *(vLLM `Qwen2Model.forward`의 `idx+1` 추출 위치와 100% 정합 검증)*
2. **`d2t` 한국어 핵심 `32,768` 어휘 압축**: `26k` 응답 토큰 **100.00% 커버리지**(고유 토큰 `20,777`개 포함)를 유지하면서 `lm_head` 파라미터와 연산량을 `152,064 → 32,768` (**4.6배 축소**).
3. **3-Step Training-Time Test (TTT)**: 자기 자신의 `prenorm` 은닉 상태를 연쇄 입력해 `k=0, 1, 2` 다단계 예측 직접 훈련 (`soup` & `grpo` Dual-Teacher, `2.0 ep`, `Eval p0/p1/p2`: `soup 81.5/77.3/73.8%`, `grpo 84.7/80.9/77.7%`).

---

## 3. 최종 검증 결과

### 3.1 품질 무손실 & 저배치(`B=1 / B=4`) 종합 성적 (`eval_one_sd.py`, L4 GPU, 850문항 + T1~T4)
*(평가셋: `Ko-GSM8K` 200, `KMMLU` 250, `KoBEST-COPA` 250, `Ko-Judge` Unseen 200, `temperature=0.0`, `CUDA Graph ON`)*

| Model / Method | Ko-GSM8K | KMMLU | COPA | Ko-Judge | **vs 7B 평균** | `B=1` TPS | `B=4` TPS | `B=64` TPS | Acc / $\tau$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`5.15B-soup2575-AWQ` (단독)** | 56.0% | 34.4% | 76.0% | 80.5% | **83.0%** | 72.0 (`1.00x`) | 197.8 (`1.00x`) | 1539.8 | - |
| + **Route 1 (`8L + FP8`, `K=3`)** | 55.0% | 34.0% | 76.0% | 83.0% | **83.2%** | 142.8 (**1.98x**) | 398.6 (**2.02x**) | 1818.4 (`1.18x`) | 65.97% / 2.98 |
| + **Route 2 (`EAGLE-3 + FP8`, `K=3`)** | 53.5% | 35.6% | 76.8% | 81.5% | **83.3%** | **156.8 (2.18x)** | **446.4 (2.26x)** | **2000.4 (1.30x)** | **71.38% / 3.14** |
| **`5.15B-grpo` (단독 BF16)** | 58.0% | 38.8% | 78.4% | 86.5% | **88.5%** | 27.1 (`1.00x`) | 77.1 (`1.00x`) | 1025.5 | - |
| + **Route 1 (`12L`, `K=5`)** | 58.5% | 37.2% | 77.6% | 85.0% | **87.2%** | 74.8 (**2.76x**) | 216.2 (**2.81x**) | 1668.7 (`1.63x`) | 62.70% / 4.14 |
| + **Route 2 (`EAGLE-3 + FP8`, `K=5`)** | 57.5% | 37.6% | 77.2% | 85.5% | **87.1%** | **83.6 (3.09x)** | **248.3 (3.22x)** | **1806.0 (1.76x)** | 61.21% / 4.06 |

> **핵심 하이라이트**: **`16-bit BF16 5.15B-grpo + EAGLE-3`**(`B=1: 83.6 tok/s`, `B=4: 248.3 tok/s`)가 **`4-bit AWQ` 단독 속도**(`B=1: 72.0 tok/s`, `B=4: 197.8 tok/s`)를 **16~26% 역전**했습니다.

### 3.2 일반 다양 프롬프트 20문항 교차 측정 (`Batch=1`, `L4` vs `G4`)
*(상식·요약·수리 CoT·판사·JSON·코딩 혼합, `max_tokens=256`)*

| 환경 | Target 모델 | Baseline | Route 1 (`8L/12L`) | Route 2 (`EAGLE-3 + FP8`) |
| :--- | :--- | :---: | :---: | :---: |
| **L4** | `5.15B-soup2575-AWQ` | 71.7 tok/s | 125.4 (`1.75x`, `K=3`) | **132.4 (`1.85x`, `K=3`)** |
| **L4** | `5.15B-grpo (BF16)` | 27.1 tok/s | 63.3 (`2.34x`, `K=5`) | **66.5 (`2.45x`, `K=5`)** |
| **G4** | `5.15B-soup2575-AWQ` | 290.0 tok/s | **473.2 (`1.63x`, `K=3`)** *(vs 기성 24L K=5 `1.03x`)* | *(L4에서 우위 검증)* |
| **G4** | `5.15B-grpo (BF16)` | 135.2 tok/s | **289.2 (`2.14x`, `K=5`)** *(vs 기성 24L K=5 `1.68x`)* | - |
| **G4** | `Qwen2.5-7B-Instruct` | 92.4 tok/s | **183.1 (`1.98x`, `K=5`)** | - |

---

## 4. `vLLM 0.34.0` 바로 실행 코드

```python
from vllm import LLM, SamplingParams

# [추천 1] 5.15B 전용 최고속 가속 (Route 2: EAGLE-3 + FP8)
llm = LLM(
    model="orthia/qwen2.5-5.15b-soup2575-AWQ",  # 또는 "orthia/qwen2.5-5.15b-grpo"
    dtype="auto",
    enforce_eager=False,
    speculative_config={
        "method": "eagle3",
        "model": "orthia/qwen2.5-5.15b-eagle3-ko",
        "quantization": "fp8",
        "num_speculative_tokens": 3,  # GRPO BF16 사용 시 5 추천
    },
)

# [추천 2] Qwen2.5-7B까지 아우르는 범용 한국어 Draft (Route 1: 12L / 8L)
# llm = LLM(
#     model="Qwen/Qwen2.5-7B-Instruct",
#     enforce_eager=False,
#     speculative_config={
#         "method": "draft_model",
#         "model": "orthia/qwen2.5-draft-12L-ko",
#         "num_speculative_tokens": 5,
#     },
# )
```

---

## 5. 솔직한 한계 & 엔지니어링 회고

1. **수치적 비결정성 (`Batch Invariance` 부재)**: `temperature=0.0`에서도 Baseline과 검증 배치 크기(`1` vs `K+1`) 차이로 인한 BF16/FP16 부동소수점 반올림 오차 때문에 일부 동점 토큰에서 문장이 갈릴 수 있으며(`Exact Match 30~60%`, `vs 7B` 점수 변동 `±1.4%p`), 벤치마크 평균과 정성 답변 품질은 동등하게 보존됨을 확인했습니다.
2. **가속비의 도메인 의존성**: `Ko-GSM8K` 등 한국어 CoT 서술 비중이 높은 작업(`2.18~3.22x`)에 비해, 예측 변동성이 큰 JSON/단답/코딩 혼합 프롬프트에서는 다소 완만하게(`1.85~2.45x`) 나타납니다.
3. **`EAGLE-3` FFN 폭 & TTT 스텝 트레이드오프**: 본 구현에서는 `FFN=10,752` (`317.5M` 활성)와 `TTT=3`을 선택해 첫 토큰(`p0`) 적중률은 높였으나, 향후 `FFN=4096~6144` 축소 및 `TTT=5` 확장을 적용하면 `K=5` 뒷단(`p3, p4`)과 Draft 경량화를 추가로 개선할 여지가 있습니다.
4. **대배치 및 GPU 대역폭 조건**: L4(`300 GB/s`)에서는 `Batch=64`까지도 가속(`1.30~1.76x`)이 유지되었으나, G4(`GDDR7`)처럼 초고대역폭 GPU에서는 `Batch>=10` 이상에서 검증 연산 병목으로 `AWQ` 기준 속도 역전(`0.82x`)이 관찰되었습니다.
