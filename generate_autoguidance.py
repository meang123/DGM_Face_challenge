"""Autoguidance 추론 — 두 LFM(velocity) 체크포인트를 velocity space 에서 결합.

근거(코드 검증 완료):
  - edm2 generate_images.py:87 `ref_Dx.lerp(Dx, guidance)` == w*main + (1-w)*bad (w=guidance).
    guidance==1 이면 메인만. 동일 형태를 velocity 로 그대로 가져온다.
  - LFM 규약: t=1 노이즈 -> t=0 데이터(train_flow_latent.py:148, sample_from_model:42),
    z_0 = encode*scale_factor 이므로 디코딩은 z/scale_factor (test_flow_latent.py:193).
  - DiT.forward(t, x, y=None): y=None 이면 내부에서 dummy(uncond) 라벨 사용 -> FFHQ/CelebV-HQ
    unconditional 에 적합(DiT.py:252-260).
  - 추론은 backprop 불필요 -> 비-adjoint `torchdiffeq.odeint` 사용(학습용 odeint_adjoint 보다 가볍다).
  - 체크포인트는 accelerate/DDP 로 'module.' 접두사가 붙을 수 있다(test_flow_latent.py:140-141 가
    key[7:] 로 제거). 단일 프로세스 파인튜닝본엔 접두사가 없을 수 있어 '있을 때만' 제거한다.
"""

import argparse
import os

# 작은 GPU(≤12GB)에서 두 DiT 모델 상주 + dopri5 단편화로 VAE 디코드가 OOM 나는 것을 완화.
# 할당자 설정일 뿐 수치/이미지에는 영향 없음. 사용자가 미리 설정하면 그 값을 존중(setdefault).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn
import torchvision
from diffusers.models import AutoencoderKL
from models import create_network
from omegaconf import OmegaConf
from torchdiffeq import odeint

# 추론 가속: TF32 matmul 허용 (H200에서 fp32 대비 ~3-4x, 정밀도 영향 미미).
# generate 는 별도 프로세스라 train 의 설정과 무관하게 여기서 직접 켠다.
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def setup_determinism(seed):
    """재현용(최종 제출 생성 전용): 모든 RNG 시드 + 결정성 커널 + TF32 off.

    그리드 탐색(run_grid)은 속도를 위해 --deterministic 를 넘기지 않으므로 호출되지 않는다
    (TF32 on, adaptive solver 유지). 최종 제출 pool 생성에서만 --deterministic 로 켠다.
    use_deterministic_algorithms 는 CUBLAS_WORKSPACE_CONFIG=:4096:8 환경변수가 필요하며,
    warn_only=True 라 결정적 구현이 없는 op 는 경고만 내고 진행한다.
    """
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # CUDA 기본 generator 포함 시드
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def build_args_from_config(exp_dir):
    """학습 시 저장된 config.yaml 로 네트워크 생성용 args 를 복원.

    train_flow_latent.py 가 OmegaConf.save(vars(args), exp/config.yaml) 로 저장한다(검증 완료).
    """
    cfg = OmegaConf.load(os.path.join(exp_dir, "config.yaml"))
    cfg = OmegaConf.to_container(cfg, resolve=True)
    return argparse.Namespace(**cfg)


class AutoGuidedFlow(nn.Module):
    """odeint 가 부르는 forward(t, x) 를 두 velocity 의 선형결합으로 반환.

    v_g = w*v_main + (1-w)*v_bad  (edm2 net/gnet/guidance 와 동형).
    t_lo/t_hi 가 주어지면 그 t 구간에서만 guidance 적용(guidance interval, 선택).
    """

    def __init__(self, main, bad, w, t_lo=None, t_hi=None):
        super().__init__()
        self.main, self.bad, self.w = main, bad, w
        self.t_lo, self.t_hi = t_lo, t_hi

    def forward(self, t, x):
        v_main = self.main(t, x, None)  # LFM DiT forward(t, x, y=None)
        if self.t_lo is not None:
            tt = float(t)
            if not (self.t_lo <= tt <= self.t_hi):
                return v_main  # 구간 밖: 메인만 (guidance off)
        v_bad = self.bad(t, x, None)
        return self.w * v_main + (1.0 - self.w) * v_bad


def load_model(net_args, ckpt, device):
    m = create_network(net_args).to(device).eval()
    sd = torch.load(ckpt, map_location=device)
    # 'module.' 접두사(accelerate/DDP)가 모든 key 에 있으면 제거 (test_flow_latent.py 와 동일 효과)
    if len(sd) > 0 and all(k.startswith("module.") for k in sd):
        sd = {k[len("module."):]: v for k, v in sd.items()}
    m.load_state_dict(sd)
    for p in m.parameters():
        p.requires_grad_(False)
    return m


@torch.no_grad()
def main():
    p = argparse.ArgumentParser("LFM autoguidance generation")
    p.add_argument("--exp_dir", required=True,
                   help="config.yaml 이 있는 학습 디렉토리 (saved_info/.../<exp>)")
    p.add_argument("--main_ckpt", required=True, help="메인(최종 EMA) state_dict 경로")
    p.add_argument("--bad_ckpt", required=True, help="bad(정렬 후 ~1/16) state_dict 경로")
    p.add_argument("--w", type=float, default=2.0,
                   help="guidance 강도(>1). 주의: EDM2 값(1.7~2.1)은 σ-schedule/Heun 기준이라 "
                        "LFM t-space 에선 실효 강도가 다르다 -> grid 를 넓게(1.2~4.0) 탐색")
    p.add_argument("--n", type=int, default=2000, help="생성 장수")
    p.add_argument("--batch", type=int, default=100)
    p.add_argument("--outdir", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--deterministic", action="store_true",
                   help="재현 모드: TF32 off + cudnn deterministic + 모든 RNG 시드. 최종 제출 pool "
                        "생성에만 사용(그리드 탐색엔 불필요). 고정스텝 solver(--method euler|rk4 "
                        "--steps)와 함께 쓰고, 실행 시 CUBLAS_WORKSPACE_CONFIG=:4096:8 을 설정하라.")
    p.add_argument("--method", default="dopri5",
                   choices=["dopri5", "euler", "rk4", "heun", "midpoint"])
    p.add_argument("--steps", type=int, default=50, help="고정 스텝 solver(euler/rk4 등)용")
    p.add_argument("--resume_from", type=int, default=0,
                   help="이어서 생성: 이미 만든 장수만큼 RNG를 같은 batch로 미리 소비(무거운 작업은 "
                        "건너뜀)해 처음부터 돌린 것과 bit-identical. batch 배수로 내림 정렬.")
    # guidance interval: LFM 규약은 t=1 노이즈, t=0 데이터 (t가 클수록 고노이즈).
    # guidance 는 보통 고노이즈에서 효과적이므로 t 가 큰 쪽 구간을 켠다 (예: --t_lo 0.4 --t_hi 1.0).
    # diffusion 문헌의 noise-level 구간을 그대로 넣으면 방향이 뒤집히니 주의.
    p.add_argument("--t_lo", type=float, default=None,
                   help="(선택) guidance interval 하한 (LFM: t=1 노이즈/t=0 데이터, 고노이즈는 t 큰 쪽)")
    p.add_argument("--t_hi", type=float, default=None,
                   help="(선택) guidance interval 상한 (예: 고노이즈만 켜려면 --t_lo 0.4 --t_hi 1.0)")
    p.add_argument("--vae", default="stabilityai/sd-vae-ft-mse")
    p.add_argument("--dec_batch", type=int, default=8,
                   help="VAE 디코드 청크 크기(생성 batch 와 무관, 메모리 전용). 디코드는 샘플별 "
                        "독립(conv+GroupNorm)이라 값을 바꿔도 이미지는 동일. 기본 8 은 12GB GPU "
                        "안전값 — 큰 GPU 에선 키워 디코드를 빠르게 할 수 있다.")
    a = p.parse_args()

    device = "cuda"
    os.makedirs(a.outdir, exist_ok=True)
    net_args = build_args_from_config(a.exp_dir)

    main_m = load_model(net_args, a.main_ckpt, device)
    bad_m = load_model(net_args, a.bad_ckpt, device)
    flow = AutoGuidedFlow(main_m, bad_m, a.w, a.t_lo, a.t_hi).to(device).eval()

    vae = AutoencoderKL.from_pretrained(a.vae).to(device).eval()
    sf = float(net_args.scale_factor)                    # 0.18215
    C = int(net_args.num_in_channels)                    # 4
    H = W = int(net_args.image_size) // int(net_args.f)  # 256 / 8 = 32

    # solver 설정: dopri5(adaptive) 또는 euler/rk4 등(고정 스텝)
    if a.method == "dopri5":
        ode_kwargs = dict(atol=1e-5, rtol=1e-5, method="dopri5")
    else:
        ode_kwargs = dict(method=a.method,
                          options=dict(step_size=1.0 / max(a.steps, 1)))

    if a.deterministic:
        setup_determinism(a.seed)
    else:
        torch.manual_seed(a.seed)
    resume = (a.resume_from // a.batch) * a.batch     # batch 경계로 정렬(부분 배치는 재생성)
    saved, idx = 0, 0
    while saved < a.n:
        b = min(a.batch, a.n - saved)
        x0 = torch.randn(b, C, H, W, device=device)  # t=1 노이즈 (latent)
        if idx < resume:                              # 이미 생성된 구간: RNG만 소비하고 skip
            idx += b
            saved += b
            continue
        t = torch.tensor([1.0, 0.0], device=device)  # 노이즈 -> 데이터 (LFM 규약)
        traj = odeint(flow, x0, t, **ode_kwargs)
        z = traj[-1]                                 # t=0 latent
        # 배치 전체를 한 번에 디코드하면 작은 GPU(≤12GB)에서 OOM. 디코드는 샘플별 독립이라
        # dec_batch 청크로 나눠도 이미지는 bit-identical (생성 RNG/batch 는 그대로 유지).
        imgs = torch.cat(
            [vae.decode(z[s:s + a.dec_batch] / sf).sample.clamp(-1, 1)
             for s in range(0, b, a.dec_batch)], 0)
        for j in range(b):
            torchvision.utils.save_image(
                imgs[j], os.path.join(a.outdir, f"img_{idx:05d}.png"),
                normalize=True, value_range=(-1, 1))
            idx += 1
        saved += b
        print(f"{saved}/{a.n} generated (w={a.w})")


if __name__ == "__main__":
    main()
