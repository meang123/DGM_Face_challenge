"""TopPR (Top-P & Top-R F1) — 대회 지표 (TopP&R, NeurIPS 2023).

이미지 폴더 -> InceptionV3(2048-d, torchvision) feature 추출 -> top_pr 패키지로 계산.
설치: pip install top-pr
주의: 대회의 정확한 추출기/파라미터와 100% 동일하진 않을 수 있으나(대회 코드 비공개),
      '조합 간 상대 비교'에는 유효하다. 최종 TopPR 값은 리더보드로 확인.
"""
import os

import numpy as np
import torch
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset

IMG_EXT = (".png", ".jpg", ".jpeg", ".webp")


class _ImgDir(Dataset):
    def __init__(self, root):
        self.paths = sorted(
            os.path.join(root, f) for f in os.listdir(root) if f.lower().endswith(IMG_EXT)
        )
        assert self.paths, f"이미지 없음: {root}"
        self.tf = T.Compose([
            T.Resize((299, 299)),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB"))


@torch.no_grad()
def extract_features(img_dir, device="cuda", batch=128, num_workers=8, cache=None):
    """InceptionV3 pool features (N, 2048). cache(.npy) 있으면 재사용.

    안전장치: 캐시 행 수가 img_dir 의 이미지 수와 다르면(다른 폴더/분포로 만든 stale
    캐시) 무시하고 재계산·덮어쓴다. 정렬->비정렬 전환 시 옛 정렬 캐시 오염을 자동 차단.
    """
    n_imgs = sum(1 for f in os.listdir(img_dir) if f.lower().endswith(IMG_EXT))
    if cache and os.path.exists(cache):
        cached = np.load(cache)
        if cached.shape[0] == n_imgs:
            return cached
        print("[cache stale] {}: {} rows != {} imgs in {} -> 재계산".format(
            cache, cached.shape[0], n_imgs, img_dir))
    net = models.inception_v3(weights=models.Inception_V3_Weights.IMAGENET1K_V1)
    net.fc = torch.nn.Identity()  # fc 제거 -> 2048-d pool feature
    net.eval().to(device)
    dl = DataLoader(_ImgDir(img_dir), batch_size=batch, num_workers=num_workers)
    feats = []
    for x in dl:
        feats.append(net(x.to(device)).cpu().numpy())
    feats = np.concatenate(feats, 0).astype(np.float32)
    if cache:
        np.save(cache, feats)
    return feats


def compute_toppr(gen_dir, ref_dir, device="cuda", ref_cache="toppr_ref_feat.npy"):
    """{'TopPR': F1, 'TopP': fidelity, 'TopR': diversity} 반환. 실패 시 예외."""
    from top_pr import compute_top_pr

    ref = extract_features(ref_dir, device, cache=ref_cache)
    gen = extract_features(gen_dir, device)
    try:
        out = compute_top_pr(
            real_features=ref, fake_features=gen,
            alpha=0.1, kernel="cosine", random_proj=True, f1_score=True,
        )
    except TypeError:  # 패키지 버전별 시그니처 차이 대비
        out = compute_top_pr(real_features=ref, fake_features=gen)

    def pick(*keys):
        for k in keys:
            if isinstance(out, dict) and out.get(k) is not None:
                return float(out[k])
        return None

    return {
        "TopPR": pick("Top_pr", "top_pr", "f1", "F1", "Top_F1"),
        "TopP": pick("fidelity", "Top_p", "precision"),
        "TopR": pick("diversity", "Top_r", "recall"),
    }
