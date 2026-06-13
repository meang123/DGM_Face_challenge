# 재현성 평가 체크리스트 (Reproducibility Checklist)

대회 재현성 평가 요구사항 — **(1) 모델·제출물 소스코드, (2) 사용 난수 seed** — 을
이 레포지토리가 만족하는지 항목별로 점검·검증한 결과입니다.
최종 제출물: **`sub_joint_qrand.zip`** (1000장) · LB **FID 28.5479 / IS 4.5755 / KID 0.0032 / TopPR 0.8610**.

검증 환경: 로컬 `conda activate RL` (torch 2.7.0+cu128), `git` 트래킹 기준(= GitHub 업로드 내용).
범례: ✅ 통과 · ⚠️ 통과(주의/문서화됨) · ❌ 미충족.

---

## A. 요구사항 1 — 소스코드 (모델 + 제출물)

| # | 점검 항목 | 결과 | 근거/검증 방법 |
|---|---|---|---|
| A1 | 제출물(1000장) 생성 코드가 레포에 있다 | ✅ | `generate_autoguidance.py`(풀 생성) + `select_submission.py`(1000장 선택). |
| A2 | 학습 코드가 레포에 있다 | ✅ | `train_flow_latent.py`(LFM + LayerSync 인라인) + `models/DiT.py` + `datasets_prep/` + `EMA.py` + `precompute_latents.py`. |
| A3 | 평가 코드가 레포에 있다 | ✅ | `eval_metrics.py`(FID/IS/KID + precision/recall) + `toppr.py`(TopPR). |
| A4 | **소스코드 self-contained** — 트래킹된 `.py` 의 모든 import 가 pip 패키지 또는 레포 내 모듈로 해소 | ✅ | import 그래프 폐쇄 확인: `train_flow_latent→{datasets_prep,EMA,models}`, `models/__init__→models/DiT`, `datasets_prep/__init__→celebvhq_dataset`, `generate_autoguidance→models`, `eval_metrics→toppr`, `curate→toppr`. **누락 모듈 0건.** |
| A5 | `models/DiT.py` 백본 self-contained | ✅ | 외부 의존 = `timm`,`torch`,`numpy` 뿐. `DiT_models["DiT-L/2"]` 존재(depth 24/hidden 1024). |
| A6 | `.pyc` 전용 폴더가 재현을 막지 않는다 | ✅ | `LayerSync/`·`models/guided_diffusion/` 는 `.pyc` 잔재만 있고 **어떤 트래킹 코드도 import 안 함**. `.gitignore(__pycache__/)` 로 **GitHub 업로드 제외** → `git ls-files` 에 미포함 확인. |
| A7 | 오픈소스 출처·clone·수정 파일이 문서화됨 | ✅ | `README.md` §「오픈소스 클론 가이드 · 수정/사용 파일」 — LFM(clone+트리밍), Autoguidance(재구현), LayerSync(손실 이식) URL·라이선스·파일 매핑 표 포함. |
| A8 | 출처 URL 이 실제로 유효(adversarial 검증) | ✅ | 웹 fetch 로 확인: `github.com/VinAIResearch/LFM`(AGPL-3.0), `github.com/NVlabs/edm2`(CC BY-NC-SA), `github.com/vita-epfl/LayerSync`(MIT). |
| A9 | 큐레이션·평가 코드가 제출물과 일치 | ✅ | `cand_joint_on_quota_rand_idx.json`(1000 idx, 고유, 범위 1–1999) → `select_submission.py`. |

### A 비고 (참고용·orphan 코드 — 재현 임계경로 아님, 정상)
- `ddp_utils.py` — **dead**(어떤 파일도 import 안 함; 학습은 `accelerate` 사용). LFM clone 잔재, 무해.
- `run_grid.py` / `curate.py` / `resize_noalign.py` — 실험용 독립 스크립트. 최종 제출 경로는 `select_submission.py` 사용.
- `resize_noalign.py`·`exp/config.yaml` 에 RunPod 절대경로(`/workspace/...`) 잔존 — **생성**엔 무영향(generate 는 config 의 아키텍처 필드만 읽음). **학습** 재현 시 `datadir` 만 수정.

---

## B. 요구사항 2 — 사용 난수 seed

| # | 단계 | seed | 결과 | 근거 |
|---|---|---|---|---|
| B1 | 최종 제출물 생성(풀) | **0** | ✅ | `generate_autoguidance.py --seed 0` (README Stage 1). `torch.manual_seed(0)`. |
| B2 | 큐레이션 인덱스 산출 | **0** | ✅ | kmeans(k=100) + 군집내 random, `np.random.default_rng(0)` → `cand_joint_on_quota_rand_idx.json` 로 **동결**. |
| B3 | 최종 선택(`select_submission.py`) | (불필요) | ✅ | 동결 인덱스를 읽기만 함 → **seed 무관, 완전 결정적**. |
| B4 | 학습 | **1024** | ✅ | `train_flow_latent.py --seed`(기본 1024), `exp/config.yaml: seed: 1024`, `accelerate set_seed(seed+rank)`. |
| B5 | 고정 파라미터 명시 | — | ✅ | README: seed 0, **w 1.05**, **batch 200(고정)**, solver dopri5. |

---

## C. 제출물 재현 (실측 검증)

| # | 점검 항목 | 결과 | 실측 근거 |
|---|---|---|---|
| C1 | **번들 풀 + 선택 → 제출물 비트 동일** | ✅ | `select_submission.py --pool pool_on_w1.05` 결과를 `sub_joint_qrand.zip` 과 `cmp` 비교 → **1000/1000 IDENTICAL, 0 different**. (torch·GPU 불필요) |
| C2 | 번들 풀 무결성 | ✅ | `pool_on_w1.05/` = 정확히 2000장(`img_00000`–`img_01999`). |
| C3 | 제출물 zip 무결성 | ✅ | `sub_joint_qrand.zip` = 1000장(`0000.png`–`0999.png`), ZIP_STORED. |
| C4 | 가중치로 풀 **픽셀 단위** 재생성 | ⚠️ | **설계상 불가**: dopri5(adaptive)+TF32 라 GPU·부동소수 차이에 카오스적 → 다른 GPU 면 ~992/1000 다른 얼굴. **재채점(분포·진위) 시 점수 유사**(README §①). C1 의 번들 풀 경로로 비트 재현을 보장. |

---

## D. 가중치 제출물 (최대 5GB) — 실측 재확인

| 파일 | 크기 | 용도 |
|---|---|---|
| `model_120.pth` | 1.703 GB | autoguidance main (파인튜닝 120ep) |
| `model_10.pth` | 1.703 GB | autoguidance bad (같은 런 10ep) |
| `vae_sdmse/` | 0.312 GB | latent→이미지 디코더 |
| **합계** | **3.717 GB** | **≤ 5GB ✅** |

→ 결론: **`model_120.pth` + `model_10.pth` + `vae_sdmse/` (3.717GB)** 를 이메일 제출. (학습 가중치 model_120+model_10 만으로는 3.405GB.)

---

## E. 푸시 전 필수 조치 (Action items)

- [ ] **커밋 누락**: 현재 `README.md`·`select_submission.py`(+ 본 체크리스트) 는 working tree 에만 있고
      마지막 커밋에 없음. `git add -A && git commit` 후 push 해야 개선된 내용이 GitHub 에 반영됨.
- [ ] (선택) `requirements.txt` 에 평가용 `torch-fidelity`·`top-pr` 추가(현재는 docstring 안내만).
      einops 는 미사용(트래킹 코드 import 없음).
- [ ] 가중치 이메일: 위 D 의 3개(`model_120.pth`,`model_10.pth`,`vae_sdmse/`) 만 첨부.

---

### 종합 판정
- 요구사항 1(소스코드): **✅ 충족** — 모델·생성·큐레이션·평가·학습 전 파이프라인 self-contained, 출처/수정 문서화.
- 요구사항 2(seed): **✅ 충족** — 생성 0 / 큐레이션 0 / 학습 1024, 전부 명시.
- 제출물 재현: **✅** 큐레이션 단계 비트 동일(1000/1000) 실측. 생성 픽셀 재현은 설계상 불가하나 분포 재현으로 대체(문서화됨).
- 가중치: **✅** 3.72GB(≤5GB) 번들 확정.
- ⚠️ **단, 위 E 의 커밋을 반드시 수행한 뒤 push** 할 것.
