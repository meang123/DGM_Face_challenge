#!/usr/bin/env bash
# 최종 제출물(sub_joint_qrand.zip) 재현 — seed 고정.
# 가중치는 exp/model_120.pth, exp/model_10.pth, VAE 는 ./vae_sdmse 에 둔다.
set -euo pipefail

SEED=0      # 생성·큐레이션 모두 seed 0 (큐레이션 인덱스는 seed 0 으로 산출되어 동결됨)
W=1.05      # autoguidance guidance weight
N=2000      # 생성 풀 크기
BATCH=200   # 고정 — 바꾸면 난수 정렬이 달라져 이미지가 어긋난다

echo "[Stage 1] autoguidance 풀 ${N}장 생성 (seed=${SEED}, w=${W}, dopri5)"
python generate_autoguidance.py \
  --exp_dir exp --main_ckpt exp/model_120.pth --bad_ckpt exp/model_10.pth \
  --w "$W" --n "$N" --batch "$BATCH" --seed "$SEED" --method dopri5 \
  --vae vae_sdmse --outdir out/on_w1.05

echo "[Stage 2] 고정 인덱스(seed 0)로 1000장 선택 → sub_joint_qrand.zip"
python select_submission.py --pool out/on_w1.05 --out sub_joint_qrand

echo "완료: sub_joint_qrand.zip"
echo
echo "참고: Stage 1 은 adaptive dopri5 라 GPU/부동소수 차이로 풀이 픽셀 단위로는"
echo "      달라질 수 있다(재채점 시 점수는 유사). 큐레이션을 비트 단위로 검증하려면"
echo "      동봉된 원본 풀을 사용하라:"
echo "      python select_submission.py --pool pool_on_w1.05 --out sub_joint_qrand"
