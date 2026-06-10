"""본 실험은 LFM 의 DiT-L/2 백본만 사용한다(config.model_type = "DiT-L/2").

원본 LFM `models/` 에는 EDM/ADM-UNet 등 다른 백본도 있으나 이 실험에서 쓰지 않아 제외했다
(불필요한 의존성 tensorflow/transformers 도 함께 제거). 동작은 DiT 경로에서 원본과 동일하다.
"""
from .DiT import DiT_models


def create_network(config):
    assert "DiT" in config.model_type, (
        f"이 레포는 DiT 백본만 포함합니다(사용 모델: DiT-L/2). 받은 model_type={config.model_type}")
    return DiT_models[config.model_type](
        img_resolution=config.image_size // config.f,
        in_channels=config.num_in_channels,
        label_dropout=config.label_dropout,
        num_classes=config.num_classes,
    )
