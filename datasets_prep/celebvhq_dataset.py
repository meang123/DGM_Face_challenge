import os

import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset


class CelebVHQImageFolder(Dataset):
    """전처리된 CelebV-HQ 256x256 (FFHQ-aligned) 이미지 폴더를 읽는 데이터셋.

    LFM 규약(`--centered`, [-1, 1] 스케일)에 맞춰 이미지를 [-1, 1] 로 반환한다.
    라벨은 unconditional 이므로 0 을 반환한다(학습 루프에서 use_label=False 라 무시됨).
    LFM 학습 루프는 is_latent_data=False 경로로 매 step VAE 즉석 인코딩하므로
    여기서는 정규화된 RGB 텐서만 주면 된다.
    """

    def __init__(self, root, image_size=256):
        exts = (".png", ".jpg", ".jpeg", ".webp")
        self.paths = sorted(
            os.path.join(root, f) for f in os.listdir(root) if f.lower().endswith(exts)
        )
        assert len(self.paths) > 0, f"이미지가 없습니다: {root}"
        self.tf = T.Compose(
            [
                T.Resize(image_size),
                T.CenterCrop(image_size),
                T.ToTensor(),  # [0, 1]
                T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),  # -> [-1, 1]
            ]
        )

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.tf(img), 0


class CelebVHQLatents(Dataset):
    """사전계산된 SD-VAE latent (N, 4, 32, 32) 텐서를 RAM 에서 제공.

    precompute_latents.py 가 저장한 latents.pt 를 읽는다. 학습 루프(train_flow_latent.py)는
    dataset 이름에 'latent' 가 들어가면 VAE 즉석 인코딩을 건너뛰고 z_0 = x_0 * scale_factor
    경로를 탄다. scale_factor 는 학습에서 곱하므로 여기 latent 엔 적용하지 않는다(즉석 경로와 동일).
    """

    def __init__(self, root, fname="latents.pt"):
        path = root if root.endswith(".pt") else os.path.join(root, fname)
        self.lat = torch.load(path, map_location="cpu")  # (N, 4, 32, 32), fp16 저장
        assert self.lat.ndim == 4, f"latents.pt shape 이상: {tuple(self.lat.shape)}"

    def __len__(self):
        return self.lat.shape[0]

    def __getitem__(self, i):
        return self.lat[i].float(), 0
