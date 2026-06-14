# DGM Face Generation Challenge — 재현 가이드

팀 `meang_sungjoo` 최종 제출물(**`sub_joint_qrand.zip`**, 1000장)의 재현 절차입니다.
리더보드 점수: **FID 28.5479 / IS 4.5755 / KID 0.0032 / TopPR 0.8610**.

- **GitHub (Public):** https://github.com/meang123/DGM_Face_challenge
- **최종 생성 seed: `0`** (batch 200, w 1.05, solver dopri5)

---

## Models & Methodology (사용 모델 및 방법론)

- **Base model:** Latent Flow Matching (LFM), backbone **DiT-L/2**. VAE latent(32×32×4)
  공간에서 velocity field 를 학습하는 flow-matching 생성모델. 공개 **FFHQ-256 사전학습
  체크포인트**에서 출발.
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
| VAE decode chunk | `--dec_batch` (기본 8 — **메모리 전용, 이미지엔 무관**). 12GB GPU 도 batch 200 그대로 실행 가능 |
| solver | dopri5 (adaptive) |
| 생성 장수 | 2000 (풀) → 큐레이션으로 1000 |
| 선택 인덱스 | `cand_joint_on_quota_rand_idx.json` (seed 0 산출, 고정) |

생성은 2단계입니다 — **Stage 1** `generate_autoguidance.py` 로 2000장 풀 생성 →
**Stage 2** `select_submission.py` 로 고정 인덱스에 따라 1000장 선택.

```bash
# Stage 1 — 2000장 풀 생성 (이메일로 받은 model_120.pth / model_10.pth 를 exp/ 에 둔 뒤 실행)
#   실제 제출 풀과 동일 설정: adaptive dopri5 + TF32(--deterministic 미사용), seed 0, batch 200
python generate_autoguidance.py \
  --exp_dir exp --main_ckpt exp/model_120.pth --bad_ckpt exp/model_10.pth \
  --w 1.05 --n 2000 --batch 200 --seed 0 --method dopri5 \
  --vae stabilityai/sd-vae-ft-mse --outdir out/on_w1.05

# Stage 2 — 고정 인덱스(seed 0)로 정확히 1000장 선택 → sub_joint_qrand.zip
python select_submission.py --pool out/on_w1.05 --out sub_joint_qrand
```

> Stage 1 은 `--deterministic` 없이 adaptive dopri5 로 돌리므로(실제 제출과 동일) GPU·부동소수
> 차이로 풀이 픽셀 단위로는 달라질 수 있습니다(아래 ① 참고). 픽셀 단위 검증이 목표라면 Stage 1 을
> 건너뛰고 동봉된 `pool_on_w1.05/` 로 ②의 명령만 실행하세요.
>
> **GPU 메모리:** autoguidance 는 두 DiT-L/2 모델이 동시 상주해 메모리를 많이 씁니다. 12GB GPU
> (RTX 5070 등)에서도 돌도록 VAE 디코드를 `--dec_batch`(기본 8) 청크로 처리하고
> `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 를 자동 설정합니다(둘 다 이미지 불변 —
> 디코드는 샘플별 독립, 할당자 설정은 수치 무영향). **batch 200 은 그대로 유지**해도 됩니다.
> 큰 GPU 면 `--dec_batch` 를 키워 디코드를 더 빠르게 할 수 있습니다.

---

## Docker (재현 환경)

대회 요구 「Environment Configuration File」 충족용. 이미지는 **환경(torch 2.7.0 / CUDA 12.8
/ cuDNN9)** 만 담고, 가중치·풀은 런타임에 `-v` 로 마운트합니다(이미지 경량 유지).

```bash
docker build -t dgm-face .

# 가중치를 exp/model_120.pth, exp/model_10.pth, VAE 를 ./vae_sdmse 에 둔 번들에서:
docker run --gpus all -v "$PWD":/workspace dgm-face bash reproduce.sh    # Stage 1+2

# 큐레이션만 비트 단위 검증(GPU 불필요):
docker run -v "$PWD":/workspace dgm-face \
  python select_submission.py --pool pool_on_w1.05 --out sub_joint_qrand
```

- Base: `pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime` (cu128 — RTX 50xx/Blackwell sm_120 필수).
- `reproduce.sh` 가 **seed 0 / w 1.05 / batch 200 / dopri5** 를 고정해 Stage 1+2 를 실행합니다.
- GPU 사용에는 호스트에 NVIDIA 드라이버 + `nvidia-container-toolkit` 가 필요합니다.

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
→ 생성된 1000장이 동봉된 제출본과 **1000/1000 이미지(PNG 픽셀) 비트 동일**(검증 완료).
zip 컨테이너 md5 는 내부 파일 mtime 차이로 달라질 수 있으나 **채점 대상인 이미지 자체는 동일**하므로 점수에 영향 없습니다.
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
| `Dockerfile`, `.dockerignore` | 재현 환경(torch 2.7.0 / CUDA 12.8 / cuDNN9). 「Environment Configuration File」 |
| `reproduce.sh` | Stage 1+2 원클릭 재현(seed 0 / w 1.05 / batch 200 / dopri5 고정) |
| `pool_on_w1.05/` | 생성 풀 2000장 — ② 검증 기준 |
| `sub_joint_qrand.zip` | 실제 제출 1000장 — 대조용 |
| `requirements.txt` | 추론(생성) 의존성(torch 2.7.0 / CUDA 12.8). **평가**는 추가로 `torch-fidelity`·`top-pr`, **학습**은 추가로 `accelerate`·`wandb` + CelebV-HQ 비정렬 데이터셋 필요 |

---

## 출처 · 오픈소스 클론/수정 (재현 평가용)

LFM 위에 **비정렬 CelebV-HQ 파인튜닝 + Autoguidance + stratified 큐레이션**을 얹었습니다.
**코드를 git clone 한 것은 LFM 하나**이고, Autoguidance·LayerSync 는 **방법(수식/손실)만 본 레포에 직접 구현**했습니다
(원본 repo 를 import·동봉하지 않음 → pip + 본 레포 코드만으로 동작).

- **LFM** — base codebase. AGPL-3.0(`LFM_LICENSE`). `git clone https://github.com/VinAIResearch/LFM.git`
  - 그대로: `models/DiT.py`, `EMA.py` · 트리밍(DiT·celebvhq 분기만 남김): `models/__init__.py`, `datasets_prep/__init__.py`
  - 대폭 수정: `train_flow_latent.py`(LayerSync 손실 인라인 + accelerate) · 신규 작성: `datasets_prep/celebvhq_dataset.py`, `precompute_latents.py`
- **Autoguidance** (NVIDIA, NeurIPS 2024, arXiv:2406.02507) — edm2 `generate_images.py` 의 `lerp` 수식을
  `generate_autoguidance.py` 에 velocity 공간으로 재구현(`v=w·v_main+(1−w)·v_bad`). 참고: github.com/NVlabs/edm2
- **LayerSync** (EPFL, MIT, arXiv:2510.12581) — `transport.py` 의 cosine 자기증류 손실을
  `train_flow_latent.py` 에 이식(블록 8↔16, λ=0.2). 참고: github.com/vita-epfl/LayerSync

> `LayerSync/`·`models/guided_diffusion/` 폴더는 `.pyc` 잔재(소스 없음)로 import 되지 않으며 `.gitignore` 로 GitHub 업로드에서 제외됩니다.

---

## 가중치 (이메일 5GB 채널 — 합 ≈ 3.72GB ≤ 5GB)

| 파일 | 크기 | 용도 |
|---|---|---|
| `model_120.pth` | 1.70 GB | autoguidance **main** (비정렬 파인튜닝 120ep) |
| `model_10.pth` | 1.70 GB | autoguidance **bad** (같은 런 10ep) |
| `vae_sdmse/` (SD-VAE-ft-mse) | 0.32 GB | latent→이미지 디코더 |

받은 `model_120.pth`·`model_10.pth` 를 `exp/` 에 두면 위 **Stage 1** 이 그대로 동작합니다
(`vae_sdmse/` 동봉 시 `--vae vae_sdmse`, 미동봉이면 기본값으로 HuggingFace 자동 다운로드).
`*.pth`/`vae_sdmse/` 는 `.gitignore` 로 레포 미포함.

- 인터넷 수집 실제 이미지·외부 생성 서비스 결과물은 일절 사용하지 않았으며, 모두 위 파이프라인으로 직접 생성·선택했습니다.


