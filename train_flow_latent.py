# ---------------------------------------------------------------
# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
#
# This work is licensed under the NVIDIA Source Code License
# for Denoising Diffusion GAN. To view a copy of this license, see the LICENSE file.
# ---------------------------------------------------------------

import argparse
import os
import shutil
from functools import partial
from time import time

import torch
from omegaconf import OmegaConf

import torch.nn.functional as F
import torch.optim as optim
import torchvision
from accelerate import Accelerator
from accelerate.utils import set_seed
from datasets_prep import get_dataset
from EMA import EMA
from models import create_network
from torchdiffeq import odeint_adjoint as odeint

# wandb 는 설치/사용이 선택이므로 가드 import (미설치 시에도 학습은 동작)
try:
    import wandb
except ImportError:
    wandb = None

# faster training
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def copy_source(file, output_dir):
    shutil.copyfile(file, os.path.join(output_dir, os.path.basename(file)))


def get_weight(model):
    size_all_mb = sum(p.numel() for p in model.parameters()) / 1024**2
    return size_all_mb


def sample_from_model(model, x_0):
    t = torch.tensor([1.0, 0.0], dtype=x_0.dtype, device="cuda")
    fake_image = odeint(model, x_0, t, atol=1e-5, rtol=1e-5, adjoint_params=model.func.parameters())
    return fake_image


# %%
def train(args):
    from diffusers.models import AutoencoderKL

    assert torch.cuda.is_available(), "Training currently requires at least one GPU."

    # Setup accelerator:
    accelerator = Accelerator()
    device = accelerator.device
    dtype = torch.float32
    set_seed(args.seed + accelerator.process_index)

    batch_size = args.batch_size

    dataset = get_dataset(args)
    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )

    model = create_network(args).to(device, dtype=dtype)
    if args.use_grad_checkpointing and "DiT" in args.model_type:
        model.set_gradient_checkpointing()

    # === [이식 1] LayerSync forward hook 등록 ============================
    # 근거(코드 검증 완료): models/DiT.py 의 DiT 는 self.blocks(=ModuleList) 를
    #   직접 보유하며 create_network 는 그 DiT 를 그대로 반환한다(DiT.py:186, 366).
    #   따라서 hook 대상은 model.blocks 이다. (sample_from_model 의 model.func 는
    #   functools.partial 의 속성일 뿐, 학습 모델 객체엔 .func 가 없다 — 런북 원안의
    #   model.func.blocks 는 여기서 AttributeError 를 낸다.)
    #   DiT-L/2 => depth=24, hidden=1024 (DiT.py:366). 블록 출력은 (N, T, D) 토큰 시퀀스.
    #   blocks[7]=8번째 블록(얕음, gradient), blocks[15]=16번째 블록(깊음, 교사·stopgrad).
    #   LayerSync README(--encoder-depth 8 --gt-encoder-depth 16) 및 transport.py
    #   L167(z1=norm(shallow); z2=norm(deep.detach()); -(z1*z2).sum) 와 동일 규약.
    #   accelerator.prepare 이전이라 raw DiT 에 직접 hook 을 건다(prepare 후에도
    #   서브모듈 객체는 동일하므로 hook 은 정상 발화).
    assert hasattr(model, "blocks"), \
        "LFM 모델 구조 점검 필요: model.blocks 가 없으면 models/DiT.py 의 ModuleList 명 확인"
    assert len(model.blocks) >= 16, \
        f"블록 수 {len(model.blocks)} < 16 — DiT-L/2(24층)인지 확인"

    _ls_feats = {}

    def _make_hook(key):
        def _hook(module, inp, out):
            _ls_feats[key] = out  # out: (N, T, D) 패치 토큰 시퀀스
        return _hook

    model.blocks[7].register_forward_hook(_make_hook("shallow"))   # 8번째 블록
    model.blocks[15].register_forward_hook(_make_hook("deep"))     # 16번째 블록

    # === [이식 2] wandb 초기화 (main 프로세스만) =========================
    if args.use_wandb and wandb is not None and accelerator.is_main_process:
        wandb.init(project=args.wandb_project, name=args.exp, config=vars(args))
    # ====================================================================

    first_stage_model = AutoencoderKL.from_pretrained(args.pretrained_autoencoder_ckpt).to(device, dtype=dtype)
    first_stage_model = first_stage_model.eval()
    first_stage_model.train = False
    for param in first_stage_model.parameters():
        param.requires_grad = False

    accelerator.print("AutoKL size: {:.3f}MB".format(get_weight(first_stage_model)))
    accelerator.print("FM size: {:.3f}MB".format(get_weight(model)))

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)

    if args.use_ema:
        optimizer = EMA(optimizer, ema_decay=args.ema_decay)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.num_epoch, eta_min=1e-5)

    data_loader, model, optimizer, scheduler = accelerator.prepare(data_loader, model, optimizer, scheduler)

    exp = args.exp
    parent_dir = "./saved_info/latent_flow/{}".format(args.dataset)

    exp_path = os.path.join(parent_dir, exp)
    if accelerator.is_main_process:
        os.makedirs(exp_path, exist_ok=True)
        # config.yaml 은 없으면 항상 저장 — FFHQ ckpt 를 넣으려고 exp_path 를 미리 만든
        # 경우에도 generate_autoguidance.py 가 읽을 config.yaml 이 보장되도록.
        config_yaml = os.path.join(exp_path, "config.yaml")
        if not os.path.exists(config_yaml):
            OmegaConf.save(vars(args), config_yaml)
    accelerator.print("Exp path:", exp_path)

    if args.resume or os.path.exists(os.path.join(exp_path, "content.pth")):
        checkpoint_file = os.path.join(exp_path, "content.pth")
        checkpoint = torch.load(checkpoint_file, map_location=device)
        init_epoch = checkpoint["epoch"]
        epoch = init_epoch
        model.load_state_dict(checkpoint["model_dict"])
        # load G
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        global_step = checkpoint["global_step"]

        accelerator.print("=> resume checkpoint (epoch {})".format(checkpoint["epoch"]))
        del checkpoint

    elif args.model_ckpt and os.path.exists(os.path.join(exp_path, args.model_ckpt)):
        checkpoint_file = os.path.join(exp_path, args.model_ckpt)
        checkpoint = torch.load(checkpoint_file, map_location=device)
        # 파인튜닝: FFHQ 가중치만 로드하고 epoch 카운터는 0 부터 시작한다.
        # (원본은 init_epoch=475 라 range(475, num_epoch+1) 이 비어 0 step 만에 종료됨.
        #  epoch=0 부터 시작해야 체크포인트도 model_8/model_120 으로 런북과 일치.)
        init_epoch = epoch = 0
        # FFHQ 사전학습 ckpt(model_475.pth)는 DDP 저장이라 'module.' 접두사가 있을 수 있음.
        # 단일 프로세스 모델 키와 불일치하므로 자동 보정(접두사 제거/추가 토글 후 재시도).
        try:
            model.load_state_dict(checkpoint)
        except RuntimeError:
            if all(k.startswith("module.") for k in checkpoint):
                checkpoint = {k[len("module."):]: v for k, v in checkpoint.items()}
            else:
                checkpoint = {"module." + k: v for k, v in checkpoint.items()}
            model.load_state_dict(checkpoint)
        global_step = 0

        accelerator.print("=> loaded init weights from {} (start at epoch 0)".format(args.model_ckpt))
        del checkpoint
    else:
        global_step, epoch, init_epoch = 0, 0, 0

    use_label = True if "imagenet" in args.dataset else False
    is_latent_data = True if "latent" in args.dataset else False
    log_steps = 0
    start_time = time()
    for epoch in range(init_epoch, args.num_epoch + 1):
        for iteration, (x, y) in enumerate(data_loader):
            x_0 = x.to(device, dtype=dtype, non_blocking=True)
            y = None if not use_label else y.to(device, non_blocking=True)
            model.zero_grad()
            if is_latent_data:
                z_0 = x_0 * args.scale_factor
            else:
                z_0 = first_stage_model.encode(x_0).latent_dist.sample().mul_(args.scale_factor)
            # sample t
            t = torch.rand((z_0.size(0),), dtype=dtype, device=device)
            t = t.view(-1, 1, 1, 1)
            z_1 = torch.randn_like(z_0)
            # 1 is real noise, 0 is real data
            z_t = (1 - t) * z_0 + (1e-5 + (1 - 1e-5) * t) * z_1
            u = (1 - 1e-5) * z_1 - z_0
            # estimate velocity (forward 시 hook 이 _ls_feats 를 채움)
            v = model(t.squeeze(), z_t, y)
            fm_loss = F.mse_loss(v, u)  # LFM 원래 velocity 손실

            # === [이식 3] LayerSync 손실 (transport.py L167 그대로) ===
            # 얕은 층(blocks[7])을 깊은 층(blocks[15], stopgrad)에 cosine 정렬.
            z1 = F.normalize(_ls_feats["shallow"], dim=-1)
            z2 = F.normalize(_ls_feats["deep"].detach(), dim=-1)  # 교사는 stopgrad
            ls_loss = (-(z1 * z2).sum(dim=-1)).mean()  # 패치·배치 평균

            loss = fm_loss + args.layersync_weight * ls_loss  # λ (기본 0.2)
            accelerator.backward(loss)
            optimizer.step()
            global_step += 1
            log_steps += 1
            if iteration % 100 == 0:
                if accelerator.is_main_process:
                    # Measure training speed:
                    end_time = time()
                    steps_per_sec = log_steps / (end_time - start_time)
                    accelerator.print(
                        "epoch {} it{} | total {:.4f} fm {:.4f} ls {:.4f} | {:.2f} it/s".format(
                            epoch, iteration, loss.item(), fm_loss.item(),
                            ls_loss.item(), steps_per_sec
                        )
                    )
                    # === [이식 4] wandb 실시간 로깅 ===
                    if args.use_wandb and wandb is not None:
                        wandb.log({
                            "loss/total": loss.item(),
                            "loss/fm": fm_loss.item(),
                            "loss/layersync": ls_loss.item(),
                            "lr": scheduler.get_last_lr()[0],
                            "epoch": epoch,
                            "global_step": global_step,
                        })
                    # Reset monitoring variables:
                    log_steps = 0
                    start_time = time()

        if not args.no_lr_decay:
            scheduler.step()

        if accelerator.is_main_process:
            if epoch % args.plot_every == 0:
                with torch.no_grad():
                    rand = torch.randn_like(z_0)[:4]
                    if y is not None:
                        y = y[:4]
                    sample_model = partial(model, y=y)
                    # sample_func = lambda t, x: model(t, x, y=y)
                    fake_sample = sample_from_model(sample_model, rand)[-1]
                    fake_image = first_stage_model.decode(fake_sample / args.scale_factor).sample
                img_path = os.path.join(exp_path, "image_epoch_{}.png".format(epoch))
                torchvision.utils.save_image(
                    fake_image,
                    img_path,
                    normalize=True,
                    value_range=(-1, 1),
                )
                # === [이식 5] 샘플 이미지 wandb 업로드 ===
                if args.use_wandb and wandb is not None:
                    wandb.log({"samples": wandb.Image(img_path),
                               "epoch": epoch, "global_step": global_step})
                accelerator.print("Finish sampling")

            if args.save_content:
                if epoch % args.save_content_every == 0:
                    accelerator.print("Saving content.")
                    content = {
                        "epoch": epoch + 1,
                        "global_step": global_step,
                        "args": args,
                        "model_dict": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                    }

                    torch.save(content, os.path.join(exp_path, "content.pth"))

            if epoch % args.save_ckpt_every == 0:
                if args.use_ema:
                    optimizer.optimizer.swap_parameters_with_ema(store_params_in_ema=True)

                torch.save(
                    model.state_dict(),
                    os.path.join(exp_path, "model_{}.pth".format(epoch)),
                )
                if args.use_ema:
                    optimizer.optimizer.swap_parameters_with_ema(store_params_in_ema=True)

    # === [이식 7] wandb 종료 (학습 루프 종료 후, train() 끝) ===
    if args.use_wandb and wandb is not None and accelerator.is_main_process:
        wandb.finish()


# %%
if __name__ == "__main__":
    parser = argparse.ArgumentParser("ddgan parameters")
    parser.add_argument("--seed", type=int, default=1024, help="seed used for initialization")

    parser.add_argument("--resume", action="store_true", default=False)
    parser.add_argument("--model_ckpt", type=str, default=None, help="Model ckpt to init from")

    parser.add_argument(
        "--model_type",
        type=str,
        default="adm",
        help="model_type",
        choices=[
            "adm",
            "ncsn++",
            "ddpm++",
            "DiT-B/2",
            "DiT-L/2",
            "DiT-L/4",
            "DiT-XL/2",
        ],
    )
    parser.add_argument("--image_size", type=int, default=32, help="size of image")
    parser.add_argument(
        "--f",
        type=int,
        default=8,
        help="downsample rate of input image by the autoencoder",
    )
    parser.add_argument("--scale_factor", type=float, default=0.18215, help="size of image")
    parser.add_argument("--num_in_channels", type=int, default=3, help="in channel image")
    parser.add_argument("--num_out_channels", type=int, default=3, help="in channel image")
    parser.add_argument("--nf", type=int, default=256, help="channel of model")
    parser.add_argument(
        "--num_res_blocks",
        type=int,
        default=2,
        help="number of resnet blocks per scale",
    )
    parser.add_argument(
        "--attn_resolutions",
        nargs="+",
        type=int,
        default=(16,),
        help="resolution of applying attention",
    )
    parser.add_argument(
        "--ch_mult",
        nargs="+",
        type=int,
        default=(1, 1, 2, 2, 4, 4),
        help="channel mult",
    )
    parser.add_argument("--dropout", type=float, default=0.0, help="drop-out rate")
    parser.add_argument("--label_dim", type=int, default=0, help="label dimension, 0 if unconditional")
    parser.add_argument(
        "--augment_dim",
        type=int,
        default=0,
        help="dimension of augmented label, 0 if not used",
    )
    parser.add_argument("--num_classes", type=int, default=None, help="num classes")
    parser.add_argument(
        "--label_dropout",
        type=float,
        default=0.0,
        help="Dropout probability of class labels for classifier-free guidance",
    )

    # Original ADM
    parser.add_argument("--layout", action="store_true")
    parser.add_argument("--use_origin_adm", action="store_true")
    parser.add_argument("--use_scale_shift_norm", type=bool, default=True)
    parser.add_argument("--resblock_updown", type=bool, default=False)
    parser.add_argument("--use_new_attention_order", type=bool, default=False)
    parser.add_argument("--centered", action="store_false", default=True, help="-1,1 scale")
    parser.add_argument("--resamp_with_conv", type=bool, default=True)
    parser.add_argument("--num_heads", type=int, default=4, help="number of head")
    parser.add_argument("--num_head_upsample", type=int, default=-1, help="number of head upsample")
    parser.add_argument("--num_head_channels", type=int, default=-1, help="number of head channels")

    parser.add_argument("--pretrained_autoencoder_ckpt", type=str, default="stabilityai/sd-vae-ft-mse")

    # training
    parser.add_argument("--exp", default="experiment_cifar_default", help="name of experiment")
    parser.add_argument("--dataset", default="cifar10", help="name of dataset")
    parser.add_argument("--datadir", default="./data")
    parser.add_argument("--num_timesteps", type=int, default=200)
    parser.add_argument(
        "--use_grad_checkpointing",
        action="store_true",
        default=False,
        help="Enable gradient checkpointing for mem saving",
    )

    parser.add_argument("--batch_size", type=int, default=128, help="input batch size")
    parser.add_argument("--num_epoch", type=int, default=1200)

    parser.add_argument("--lr", type=float, default=5e-4, help="learning rate g")

    parser.add_argument("--beta1", type=float, default=0.5, help="beta1 for adam")
    parser.add_argument("--beta2", type=float, default=0.9, help="beta2 for adam")
    parser.add_argument("--no_lr_decay", action="store_true", default=False)

    parser.add_argument("--use_ema", action="store_true", default=False, help="use EMA or not")
    parser.add_argument("--ema_decay", type=float, default=0.9999, help="decay rate for EMA")

    parser.add_argument("--save_content", action="store_true", default=False)
    parser.add_argument(
        "--save_content_every",
        type=int,
        default=10,
        help="save content for resuming every x epochs",
    )
    parser.add_argument("--save_ckpt_every", type=int, default=25, help="save ckpt every x epochs")
    parser.add_argument("--plot_every", type=int, default=5, help="plot every x epochs")
    # === [이식 6] LayerSync + wandb 인자 ===
    parser.add_argument("--layersync_weight", type=float, default=0.2,
                        help="LayerSync regularization weight (lambda); 0.1~0.7 robust")
    parser.add_argument("--use_wandb", action="store_true", default=False)
    parser.add_argument("--wandb_project", type=str, default="dgm-face-lfm-layersync")

    args = parser.parse_args()
    train(args)
