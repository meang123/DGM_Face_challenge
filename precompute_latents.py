"""CelebV-HQ-256 이미지를 SD-VAE latent 으로 사전계산 -> latents.pt.

학습 시 매 step VAE 인코딩(과 PNG 디코드)을 제거해 H200 에서 학습을 크게 가속한다.
저장 latent 에는 scale_factor 를 곱하지 않는다(학습 루프가 z_0 = x_0 * scale_factor 로 곱함).
즉석 인코딩 경로와 수학적으로 동일하며, 차이는 step 마다 다시 .sample() 하지 않고
한 번 뽑은 latent 를 고정해 재사용한다는 점뿐이다(LDM latent 사전계산의 표준 관행).

사용:
  python precompute_latents.py \
    --datadir /workspace/Dataset_conference/celebvhq_frames_ffhq_aligned_256 \
    --outdir  /workspace/Dataset_conference/celebvhq_256_latent
"""

import argparse
import os

import torch
from diffusers.models import AutoencoderKL
from torch.utils.data import DataLoader

from datasets_prep.celebvhq_dataset import CelebVHQImageFolder


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser("precompute SD-VAE latents")
    ap.add_argument("--datadir", required=True, help="aligned-256 이미지 폴더")
    ap.add_argument("--outdir", required=True, help="latents.pt 를 저장할 폴더")
    ap.add_argument("--vae", default="stabilityai/sd-vae-ft-mse")
    ap.add_argument("--image_size", type=int, default=256)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--num_workers", type=int, default=16)
    a = ap.parse_args()

    device = "cuda"
    os.makedirs(a.outdir, exist_ok=True)

    vae = AutoencoderKL.from_pretrained(a.vae).to(device).eval()
    ds = CelebVHQImageFolder(a.datadir, image_size=a.image_size)
    dl = DataLoader(ds, batch_size=a.batch, shuffle=False,
                    num_workers=a.num_workers, pin_memory=True)
    print(f"인코딩 시작: {len(ds)} 장, batch {a.batch}")

    chunks = []
    done = 0
    for x, _ in dl:
        x = x.to(device, non_blocking=True)
        z = vae.encode(x).latent_dist.sample()  # (B, 4, 32, 32) — scale_factor 미적용
        chunks.append(z.half().cpu())
        done += x.size(0)
        print(f"  {done}/{len(ds)}", flush=True)

    lat = torch.cat(chunks, 0)
    out = os.path.join(a.outdir, "latents.pt")
    torch.save(lat, out)
    print(f"저장 완료: {tuple(lat.shape)} fp16 ({lat.numel() * 2 / 1e6:.0f} MB) -> {out}")


if __name__ == "__main__":
    main()
