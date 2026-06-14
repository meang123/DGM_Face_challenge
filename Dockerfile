# DGM Face Generation Challenge — 재현 환경 (inference + curation)
# 팀 meang_sungjoo / 최종 제출물 sub_joint_qrand.zip 재현용.
#
# Base: 공식 PyTorch 2.7.0 + CUDA 12.8 + cuDNN9.
#   CUDA 12.8(cu128) 은 RTX 50xx(Blackwell, sm_120) 지원에 필수 — 다운그레이드 금지.
FROM pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_TELEMETRY=1

WORKDIR /workspace

# 추론/큐레이션 의존성. torch==2.7.0 / torchvision==0.22.0 은 베이스 이미지에 이미
# 포함되어 있어 pip 가 그대로 충족시킨다(재설치/다운그레이드 없음).
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 소스코드만 복사한다. 가중치(exp/*.pth, vae_sdmse/)·생성 풀·제출본은
# .dockerignore 로 빌드 컨텍스트에서 제외하고, 실행 시 -v 로 마운트한다(아래 사용법).
COPY . .

# 사용법:
#   docker build -t dgm-face .
#   # 가중치를 exp/ 와 vae_sdmse/ 에 둔 번들 디렉토리에서:
#   docker run --gpus all -v "$PWD":/workspace dgm-face bash reproduce.sh
# Stage 2(큐레이션)만 비트 단위로 검증하려면 GPU 없이:
#   docker run -v "$PWD":/workspace dgm-face \
#     python select_submission.py --pool pool_on_w1.05 --out sub_joint_qrand
CMD ["bash"]
