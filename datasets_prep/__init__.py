"""[슬림] 실험에 실제로 사용한 데이터셋 분기만 남긴 버전.

원본 LFM `datasets_prep` 에는 coco/ade20k/lmdb/lsun/inpainting 등 다수 데이터셋과
그에 따른 무거운 의존성(detectron2/albumentations/torchtoolbox 등)이 있으나, 이 실험은
**CelebV-HQ 만** 사용하므로 해당 분기만 남기고 모두 제거했다. 동작은 원본과 동일하다.
"""


def get_dataset(args):
    if args.dataset == "celebvhq_256":
        # FFHQ-aligned ImageFolder (학습 루프에서 즉석 VAE 인코딩)
        from datasets_prep.celebvhq_dataset import CelebVHQImageFolder
        return CelebVHQImageFolder(root=args.datadir, image_size=args.image_size)
    elif args.dataset == "celebvhq_256_latent":
        # 사전계산 latent (VAE 인코딩 스킵 -> 학습 가속). 최종 실험은 이 경로 사용.
        from datasets_prep.celebvhq_dataset import CelebVHQLatents
        return CelebVHQLatents(args.datadir)
    raise ValueError(f"이 레포는 CelebV-HQ 데이터셋만 포함합니다: {args.dataset}")
