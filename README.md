# DGM Face Generation Challenge — 재현 가이드

팀 `meang_sungjoo` 최종 제출물(**`sub_joint_qrand.zip`**, 1000장)의 재현 절차입니다.
리더보드 점수: **FID 28.5479 / IS 4.5755 / KID 0.0032 / TopPR 0.8610**.

- **GitHub (Public):** https://github.com/meang123/DGM_Face_challenge
- **최종 생성 seed: `0`** (batch 200, w 1.05, solver dopri5)

---

## Models & Methodology (사용 모델 및 방법론)

- **Base model:** Latent Flow Matching (LFM), backbone **DiT-L/2**. VAE latent(32×32×4)
  공간에서 velocity field 를 학습하는 flow-matching 생성모델. 공개 **FFHQ-256 사전학습
  체크포인트(`model_475.pth`)** 에서 출발.
- **Fine-tuning:** CelebV-HQ 비정렬 프레임에 **120 epoch 파인튜닝**. 정칙화로 **LayerSync**
  (DiT 블록 8↔16 자기증류, stop-gradient teacher, cosine loss, λ=0.2) 적용 — 추가 파라미터 0.
- **Sampling:** **Autoguidance** — 메인(epoch 120)을 같은 학습의 약한 체크포인트(epoch 10)로
  유도. velocity space 에서 `v = w·v_main + (1−w)·v_bad`, **w=1.05**, solver dopri5.
- **Curation:** 생성한 2000장 풀에서 **층화 추출(stratified)** 로 정확히 1000장 선택
  (레퍼런스 InceptionV3 feature 에 k-means(k=100) → 군집 비율대로 quota → 군집 내 무작위, seed 0).

## Dataset (데이터셋)

- **CelebV-HQ** 영상에서 추출한 얼굴 프레임 **35,666장**을 사용. 각 프레임을 **256×256 으로
  비정렬(non-aligned, 전체 프레임 bicubic 리사이즈)** 처리해 학습/평가에 사용.
- FFHQ 식 landmark 정렬은 사용하지 **않음**(정렬 전처리는 리더보드의 native 프레임 분포와
  어긋나 점수가 크게 나빠졌기 때문 — 보고서 참고). 학습 데이터는 이 비정렬 256 세트.
- 외부 수집 실제 이미지나 외부 생성 서비스 결과물은 일절 사용하지 않음.

---

## 핵심 요약 (재현에 필요한 정확한 값)

| 항목 | 값 |
|---|---|
| 메인 가중치 | `model_120.pth` (비정렬 LayerSync 파인튜닝 120 epoch) |
| Autoguidance bad 가중치 | `model_10.pth` (같은 파인튜닝의 10 epoch 체크포인트) |
| VAE | `stabilityai/sd-vae-ft-mse` (로컬 `vae_sdmse/`) |
| guidance weight `w` | **1.05** |
| **seed** | **0** |
| batch | **200** (고정 — 바꾸면 난수 정렬이 달라져 이미지가 어긋남) |
| solver | dopri5 (adaptive) |
| 생성 장수 | 2000 (풀) → 큐레이션으로 1000 |
| 선택 인덱스 | `cand_joint_on_quota_rand_idx.json` (seed 0 산출, 고정) |

생성은 2단계입니다 — **Stage 1** `generate_autoguidance.py` 로 2000장 풀 생성 →
**Stage 2** `select_submission.py` 로 고정 인덱스에 따라 1000장 선택.

---

## 재현 검증 안내 

### ① 왜 이미지 생성으로는 "완전한" 재현이 안 되는가 — dopri5

최종 제출 풀은 **adaptive ODE solver(dopri5) + TF32** 로 생성되었습니다(속도 우선, `--deterministic` 미사용).
adaptive solver 는 부동소수 미세오차에 **카오스적으로 민감**하여, **같은 seed·같은 명령이라도 다른 GPU 에서
풀을 재생성하면 대부분의 이미지가 완전히 다른 얼굴로 나옵니다.**

- 실측(원본 H200 vs 로컬 RTX 5070, 동일 명령): 1000장 중 **8장만 ±1 이내 일치, 992장은 완전히 다름**.
- 원본 H200 환경은 더 이상 사용할 수 없으므로, **"코드+가중치로 풀을 처음부터 재생성해 제출 이미지와 픽셀을
  정확히 일치"시키는 것은 어떤 하드웨어에서도 불가능**합니다.
- 단, 재생성 이미지도 **동일 모델·동일 분포의 유효한 샘플**이라 4지표로 **재채점하면 점수는 유사**합니다
  (로컬 FID 26.87→27.77 / IS 4.54→4.34 / TopPR 0.791→0.819). → **재채점·분포·진위 확인** 방식이면 통과합니다.

### ② 권장 검증 — 제공된 풀 `pool_on_w1.05/` 로 큐레이션을 비트 단위로 확인

풀을 다시 생성하지 말고, 레포에 포함된 **원본 서버 생성 풀 `pool_on_w1.05/`(실제 생성한 2000장)** 를
그대로 사용하세요. **큐레이션(Stage 2)은 완전 결정적**이라, 이 풀에서 고정 인덱스(seed 0)로 1000장을 고르면
제출물이 **100% 비트 재현**됩니다.

```bash
python select_submission.py --pool pool_on_w1.05 --out sub_joint_qrand
```
→ 생성된 `sub_joint_qrand.zip` 이 동봉된 제출본과 **1000/1000 비트 동일**(검증 완료).
이 단계는 **torch·GPU 불필요**(Python 표준 라이브러리만 사용) — 즉시 검증할 수 있습니다.

`pool_on_w1.05/` 가 최종 제출의 **정확한 소스 풀**(autoguidance w=1.05 로 생성한 2000장)입니다.



---

## 전체 실험 코드 구성 (학습 → 생성 → 큐레이션 → 평가)

추론(생성)뿐 아니라 **실험에 사용한 전체 파이프라인 코드**를 포함합니다. (import 호환을 위해 flat 구조 유지.)

**① 학습 — LFM + LayerSync 파인튜닝**
| 파일 | 설명 |
|---|---|
| `train_flow_latent.py` | LFM(DiT-L/2) 파인튜닝 + **LayerSync 자기증류 손실 통합**(블록 8↔16, λ=0.2) |
| `models/` | DiT-L/2 백본 정의 (이 실험이 쓴 **DiT 경로만**; EDM/UNet 백본 제외) |
| `datasets_prep/` | CelebV-HQ 데이터 로더 (`celebvhq_dataset.py` + 슬림 `__init__`; 타 데이터셋 제외) |
| `EMA.py`, `ddp_utils.py` | EMA / 분산 학습 유틸 |
| `precompute_latents.py`, `resize_noalign.py` | VAE latent 사전계산 / 비정렬 256 전처리 |

> **LayerSync**: 원본(EPFL, arXiv:2510.12581)의 자기증류 손실을 `train_flow_latent.py`(DiT 블록 8↔16, λ=0.2)에
> **포팅**해 적용했습니다. 원본 repo 의 LoRA/평가 등 무관 코드는 포함하지 않습니다.

**② 생성 — Autoguidance**
| 파일 | 설명 |
|---|---|
| `generate_autoguidance.py` | autoguidance 추론 `v = w·v_main + (1−w)·v_bad` |
| `run_grid.py` | bad checkpoint × guidance weight 그리드 탐색 |
| `exp/config.yaml` | 네트워크 구성 |

**③ 큐레이션 — 최종 1000장**
| 파일 | 설명 |
|---|---|
| `curate.py` | herding / cluster / random 큐레이션 모드 |
| `select_submission.py` | **고정 인덱스로 1000장 선택 → zip**(표준 라이브러리만, GPU 불필요) |
| `cand_joint_on_quota_rand_idx.json` | 고정 선택 인덱스(seed 0) |

**④ 평가**
| 파일 | 설명 |
|---|---|
| `eval_metrics.py`, `toppr.py` | FID/IS/KID + TopPR 평가 |

**재현 산출물 / 환경**
| 파일 | 설명 |
|---|---|
| `pool_on_w1.05/` | 생성 풀 2000장 — ② 검증 기준 |
| `sub_joint_qrand.zip` | 실제 제출 1000장 — 대조용 |
| `requirements.txt` | 추론·검증 의존성(torch 2.7.0 / CUDA 12.8). **학습**은 추가로 `accelerate`·`wandb`·`lmdb` + CelebV-HQ 데이터셋 필요 |

---

## 출처(Attribution) · 가중치

- base model = **LFM**(VinAI, arXiv:2307.08698, `LFM_LICENSE`) · 정칙화 = **LayerSync**(EPFL, arXiv:2510.12581) ·
  샘플링 가이던스 = **Autoguidance**(NVIDIA, NeurIPS 2024). 본 레포는 이 위에 **비정렬 CelebV-HQ 파인튜닝
  + autoguidance + stratified 큐레이션**을 구현한 것입니다.
- **가중치**(`model_120.pth` + `model_10.pth` + `vae_sdmse/`, 합 약 3.8GB)는 GitHub 파일 크기 제한으로
  레포 미포함 — 대회 **5GB 이메일 채널**로 별도 제출.
- 인터넷 수집 실제 이미지나 외부 생성 서비스 결과물은 일절 사용하지 않았으며, 모두 위 파이프라인으로
  직접 생성·선택한 이미지입니다.


