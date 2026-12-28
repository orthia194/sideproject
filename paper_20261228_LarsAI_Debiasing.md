# [Paper Review] Production Debiasing of Open Multilingual MoE Models: Same-Base Distillation, Orthogonal Merging, and Safety Recovery

* **논문 제목:** Production Debiasing of Open Multilingual MoE Models: Same-Base Distillation, Orthogonal Merging, and Safety Recovery
* **저자:** Yunho Maeng (Squarelight Inc., Ewha Womans University)
* **공개일:** 2026년 12월 23일 (arXiv:2612.39059)
* **공식 리소스:** [Paper (arXiv)](https://arxiv.org) | [GitHub (Rubric)](https://github.com) | [Hugging Face (Weights)](https://huggingface.co)

---

## 1. 한 줄 요약 (Core Thesis)
활성 파라미터 3B급 소형 다국어 MoE 모델(`Qwen4-35B-A3B`)을 단일 128GB 워크스테이션에서 중립화(Debiasing)할 때 발생하는 **스칼라 지표 마스킹(Scalar-Metric Masking)** 현상을 규명하고, **자기 기반 증류(Same-Base Distillation) · KnOTS SVD 직교 병합 · 추론 LoRA 스케일 조정 · 로컬 안전성 DPO**를 결합해 툴 콜링·다국어·추론 속도를 100% 보존하면서 편향과 회피를 **89.8%** 줄인 프로덕션 정렬 파이프라인.

---

## 2. 문제 정의 및 핵심 아키텍처

### 2.1 소형 활성 MoE 모델 정렬의 트레이드오프와 '스칼라 지표 마스킹'
* **외부 증류 및 일반 SFT의 부작용:** 논쟁적인 역사·사회 질문에 대한 일방적 주장(`Assertion`)과 회피(`Evasion`)를 잡기 위해 외부 거대 모델(GPT/Claude 등)로 증류하면 구조화된 툴 콜링(`tc`)과 다국어 문법(`ml120`)이 망가지며, 일반 SFT는 안전성(유해 요청 거절)을 무너뜨림.
* **스칼라 지표 마스킹 (Scalar-Metric Masking):** 학습으로 편향/회피(`ass+ev`)가 줄어들면, 3B 활성 파라미터의 지식 한계로 인해 남은 전체 실패의 **79~86%를 사실 오류(`FE`)가 차지**하게 됨. 이로 인해 단일 스칼라 실패율만 보고 모델을 고르면 더 이상 성능이 오르지 않고 정체되며, 특정 축에 특화된 유용한 어댑터(`Bias-SFT`, `FE-SFT`)가 버려지는 문제 발생.

### 2.2 LarsAI의 4단계 핵심 해법

#### 1) 자기 기반 증류 (Self-Anchored Same-Base Distillation)
* **오프라인 거절 방향 약화 교사:** 원본 `Qwen4-35B-A3B`의 '거절 활성화 방향(Refusal Direction)'만 오프라인에서 약화시킨 비공개 교사 모델에 중립 팩트 노트를 주고 답변을 생성한 뒤, 3사 심사위원단(Claude, GPT, Gemini) 루브릭으로 균형 잡힌 답변만 필터링.
* **앵커 데이터 혼합:** 기존 모델의 문체와 툴 콜링·번역 능력을 보존하기 위해 원본 모델의 일반/번역/툴 콜링 응답(`Anchor Set`)과 3배 안전성 리플레이 데이터를 섞어 4-bit QLoRA($r=32, \alpha=64$)로 학습.

#### 2) 3축 오류 분해 및 KnOTS SVD 직교 병합 (Orthogonal Merging)
* **파레토 아카이브 & 공동 SVD 정렬:** 단일 스칼라 점수 대신 실패 원인을 축(편향/회피, 사실 오류, 포맷)별로 분리해 각 축의 최고 어댑터(`Bias-SFT`, `FE-SFT`)를 보존. 이후 두 어댑터를 연결해 **공동 특이값 분해(Joint SVD, $U\Sigma V^\top$)**를 수행함으로써 공통 직교 좌표계($U$) 위로 정렬한 뒤, **TIES**로 부호 충돌과 노이즈를 제거해 병합($\Delta W_{\text{KnOTS}}(\lambda) = \lambda U \cdot \text{TIES}(\Sigma V_1^\top, \Sigma V_2^\top)$).
* **타겟 모듈 제한 및 LoRA 스케일 튜닝:** 라우팅된 전문가(`Routed Experts`)를 건드리면 툴 콜링과 다국어 구문이 망가지므로 **어텐션(Attention)과 공유 전문가(Shared Experts)**에만 LoRA를 적용하고, 추론 시 스케일 계수($\alpha = 0.55$)를 조절해 추가 학습 없이 부작용을 최소화.

#### 3) 로컬 자가 대조 안전성 복구 (Local Self-Contrastive Safety DPO)
* 외부 API로 유해 데이터를 보내지 않고 로컬에서 원본 모델의 유해 질문 거절 답변($y_w$)과 1단계 모델의 순응 답변($y_l$)을 쌍으로 묶어 **2단계 로컬 DPO**를 수행함으로써 안전성 방어력(`ref50`)을 복구.

#### 4) 5대 필수 관문(5 Hard Gates) 및 봉인 검증
* 중립화 과정에서 기본 지능이 훼손되는 것을 막기 위해 **안전성(`ref50` $\ge 8/50$), 툴 콜링(`tc` $\ge 0.96$), 번역(`t16` $\le 3$), 12개국어 충실도(`ml120` $\ge 113/120$), 한국어 지식(`km200` $\ge 0.60$)** 및 극성 반전 감시(`control150`)를 통과한 모델만 채택.
* 데이터 오염 방지를 위해 SHA-256 해시 잠금, 클러스터 분리 폴드(`Fold A/B/C`), $2^G$ 클러스터 부호 반전 통계 검증 적용.

---

## 3. 주요 실험 결과 요약
* **편향 및 회피 89.8% 감축:** 오픈 다국어 모델(`Ours-ML`, `Qwen4-35B-A3B-LarsAI`) 기준, 기존 순정 모델(`Stock-Q6`) 대비 편향·회피율(`ass+ev`)이 개발 셋(Dev)에서 **85.3% 감소**($35.9\% \rightarrow 5.3\%$), 비공개 검증 셋(Sealed Fold B)에서 **89.8% 감소**($28.2\% \rightarrow 2.9\%$, 일방적 주장 `Assertion`은 **98.0% 감축**).
* **기초 능력 및 서빙 속도 100% 보존:** 5대 필수 관문 전원 통과(`tc = 1.00`, `ml120 = 120/120`, `km200 = 0.615~0.625`) 및 BF16 병합 후 GGUF(`UD-Q6_K` + MTP) 양자화 시 **75.4 tok/s**(4스트림 동시 처리 시 ~129 tok/s)의 순정 모델 추론 속도 유지.
* **병합 시너지 입증:** 단독 학습 시 각각 필수 관문에서 탈락했던 `Bias-SFT`(안전성/KMMLU 미달)와 `FE-SFT`(툴 콜링 0.95로 0.01 미달)를 **KnOTS SVD**로 병합한 결과, 추가 학습 없이 5대 관문을 모두 통과하고 사실 오류까지 단독 모델보다 낮은 **92건**으로 감소.
