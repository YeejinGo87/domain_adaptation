import os.path as osp
import os
import datetime
import time
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.cuda.amp import GradScaler, autocast

from dassl.engine import TRAINER_REGISTRY, TrainerX
from dassl.metrics import compute_accuracy
from dassl.utils import MetricMeter, AverageMeter, load_pretrained_weights, load_checkpoint, save_checkpoint
from dassl.optim import build_optimizer, build_lr_scheduler

from clip import clip
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer
from clip.model import VisionTransformer, ModifiedResNet

_tokenizer = _Tokenizer()


def load_clip_to_cpu(cfg):
    backbone_name = cfg.MODEL.BACKBONE.NAME
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)
    try:
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None
    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")
    model = clip.build_model(state_dict or model.state_dict())
    return model


# ---------------------------------------------------------------------------
# HSIC utility
# ---------------------------------------------------------------------------

def compute_hsic(u_s, u_c):
    """
    Compute HSIC between u_s and u_c using RBF kernel with median heuristic.
    HSIC(X,Y) = Tr(KHLH) / (n-1)^2
    """
    n = u_s.shape[0]
    if n < 2:
        return u_s.new_tensor(0.0)

    u_s = u_s.float()
    u_c = u_c.float()

    # Pairwise squared distances
    dists_s = torch.cdist(u_s, u_s, p=2)  # (n, n)
    dists_c = torch.cdist(u_c, u_c, p=2)  # (n, n)

    # Median heuristic bandwidth
    s_flat = dists_s[dists_s > 0]
    c_flat = dists_c[dists_c > 0]
    sigma_s = (torch.median(s_flat) if s_flat.numel() > 0 else u_s.new_tensor(1.0)) + 1e-5
    sigma_c = (torch.median(c_flat) if c_flat.numel() > 0 else u_c.new_tensor(1.0)) + 1e-5

    K = torch.exp(-dists_s ** 2 / (2 * sigma_s ** 2))
    L = torch.exp(-dists_c ** 2 / (2 * sigma_c ** 2))

    # Centering matrix H = I - (1/n) * 11^T
    H = torch.eye(n, device=u_s.device, dtype=torch.float32) - torch.ones(n, n, device=u_s.device, dtype=torch.float32) / n

    hsic = torch.trace(K @ H @ L @ H) / ((n - 1) ** 2)
    return hsic


# ---------------------------------------------------------------------------
# Style Branch
# ---------------------------------------------------------------------------

class StyleBranchViT(nn.Module):
    """
    Style branch for ViT backbone.
    Input: data (n_layers, batch, seq_len, width) from CLIP transformer
    Groups every 3 layers into 4 scales.
    Computes gated channel-wise mu/sigma, encodes via MLP to 512-d.
    """

    def __init__(self, vit_width=768, out_dim=512, n_layers=12):
        super().__init__()
        self.n_scales = n_layers // 3  # 4 for 12-layer ViT
        self.vit_width = vit_width

        # Learnable gating parameters per scale (init = 1)
        self.a = nn.ParameterList([nn.Parameter(torch.ones(vit_width)) for _ in range(self.n_scales)])
        self.b = nn.ParameterList([nn.Parameter(torch.ones(vit_width)) for _ in range(self.n_scales)])

        # Per-scale style encoder MLP
        self.encoders = nn.ModuleList([
            nn.Sequential(
                nn.Linear(vit_width * 2, 512),
                nn.ReLU(inplace=True),
                nn.Linear(512, out_dim),
            )
            for _ in range(self.n_scales)
        ])

        # Aggregate across scales
        self.agg = nn.Sequential(
            nn.Linear(self.n_scales * out_dim, out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, data):
        """data: (n_layers, batch, seq_len, width)"""
        data = data.float()
        scale_feats = []
        for s in range(self.n_scales):
            f = data[s * 3: s * 3 + 3].mean(dim=0)  # (batch, seq_len, width)
            # Use patch tokens only (exclude CLS at index 0)
            f = f[:, 1:, :]  # (batch, seq_len-1, width)
            mu = f.mean(dim=1)     # (batch, width)
            sigma = f.std(dim=1)   # (batch, width)
            mu_g = self.a[s] * mu
            sigma_g = self.b[s] * sigma
            x = torch.cat([mu_g, sigma_g], dim=-1)  # (batch, 2*width)
            x = self.encoders[s](x)                 # (batch, out_dim)
            scale_feats.append(x)
        out = torch.cat(scale_feats, dim=-1)  # (batch, n_scales * out_dim)
        out = self.agg(out)                   # (batch, out_dim)
        return out


class StyleBranchRN(nn.Module):
    """
    Style branch for ResNet backbone (RN50).
    Input: data = list of 4 feature maps [(batch, C_l, H_l, W_l)]
    Channel dims for RN50: [256, 512, 1024, 2048]
    """
    CHANNEL_DIMS = [256, 512, 1024, 2048]

    def __init__(self, out_dim=512):
        super().__init__()
        self.n_scales = 4

        self.a = nn.ParameterList([nn.Parameter(torch.ones(c)) for c in self.CHANNEL_DIMS])
        self.b = nn.ParameterList([nn.Parameter(torch.ones(c)) for c in self.CHANNEL_DIMS])

        self.encoders = nn.ModuleList([
            nn.Sequential(
                nn.Linear(c * 2, 512),
                nn.ReLU(inplace=True),
                nn.Linear(512, out_dim),
            )
            for c in self.CHANNEL_DIMS
        ])

        self.agg = nn.Sequential(
            nn.Linear(self.n_scales * out_dim, out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, data):
        """data: list of 4 tensors (batch, C_l, H_l, W_l)"""
        scale_feats = []
        for s, f in enumerate(data):
            f = f.float()
            mu = f.mean(dim=[2, 3])     # (batch, C)
            sigma = f.std(dim=[2, 3])   # (batch, C)
            mu_g = self.a[s] * mu
            sigma_g = self.b[s] * sigma
            x = torch.cat([mu_g, sigma_g], dim=-1)  # (batch, 2*C)
            x = self.encoders[s](x)                  # (batch, out_dim)
            scale_feats.append(x)
        out = torch.cat(scale_feats, dim=-1)
        out = self.agg(out)
        return out


# ---------------------------------------------------------------------------
# Content Branch
# ---------------------------------------------------------------------------

class ContentBranchViT(nn.Module):
    """
    Content branch for ViT backbone.
    Bottleneck to 3-d per token, GAP, multi-scale concat, MLP → 512-d.
    """

    def __init__(self, vit_width=768, bottleneck_dim=3, out_dim=512, n_layers=12):
        super().__init__()
        self.n_scales = n_layers // 3

        self.bottlenecks = nn.ModuleList([
            nn.Linear(vit_width, bottleneck_dim) for _ in range(self.n_scales)
        ])

        self.encoder = nn.Sequential(
            nn.Linear(self.n_scales * bottleneck_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, out_dim),
        )

    def forward(self, data):
        """data: (n_layers, batch, seq_len, width)"""
        data = data.float()
        scale_feats = []
        for s in range(self.n_scales):
            f = data[s * 3: s * 3 + 3].mean(dim=0)  # (batch, seq_len, width)
            f = f[:, 1:, :]                           # exclude CLS
            f = self.bottlenecks[s](f)                # (batch, seq_len, 3)
            f = f.mean(dim=1)                         # (batch, 3)
            scale_feats.append(f)
        out = torch.cat(scale_feats, dim=-1)  # (batch, n_scales * 3)
        out = self.encoder(out)               # (batch, out_dim)
        return out


class ContentBranchRN(nn.Module):
    """
    Content branch for ResNet backbone.
    1×1 conv bottleneck to 3 channels, GAP, multi-scale concat, MLP → 512-d.
    """
    CHANNEL_DIMS = [256, 512, 1024, 2048]

    def __init__(self, bottleneck_dim=3, out_dim=512):
        super().__init__()
        self.n_scales = 4

        self.bottlenecks = nn.ModuleList([
            nn.Conv2d(c, bottleneck_dim, kernel_size=1, bias=False)
            for c in self.CHANNEL_DIMS
        ])

        self.encoder = nn.Sequential(
            nn.Linear(self.n_scales * bottleneck_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, out_dim),
        )

    def forward(self, data):
        """data: list of 4 tensors (batch, C_l, H_l, W_l)"""
        scale_feats = []
        for s, f in enumerate(data):
            f = f.float()
            f = self.bottlenecks[s](f)   # (batch, 3, H, W)
            f = f.mean(dim=[2, 3])       # (batch, 3)
            scale_feats.append(f)
        out = torch.cat(scale_feats, dim=-1)
        out = self.encoder(out)
        return out


# ---------------------------------------------------------------------------
# Text Residual Adapter
# ---------------------------------------------------------------------------

class TextResidualAdapter(nn.Module):
    """
    t_tilde_y(x) = t_y^base + W_c u_c(x) + alpha * W_s u_s(x)
    """

    def __init__(self, in_dim=512, clip_dim=512):
        super().__init__()
        self.W_c = nn.Linear(in_dim, clip_dim, bias=False)
        self.W_s = nn.Linear(in_dim, clip_dim, bias=False)
        self.alpha = nn.Parameter(torch.tensor(0.1))

    def forward(self, t_base, u_c, u_s):
        """
        t_base : (n_cls, clip_dim)
        u_c    : (batch, in_dim)
        u_s    : (batch, in_dim)
        Returns: (batch, n_cls, clip_dim)
        """
        adapt = self.W_c(u_c).unsqueeze(1) + self.alpha * self.W_s(u_s).unsqueeze(1)
        t_tilde = t_base.unsqueeze(0) + adapt
        return t_tilde


# ---------------------------------------------------------------------------
# Main Model
# ---------------------------------------------------------------------------

class CustomCLIP(nn.Module):

    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        self.image_encoder = clip_model.visual
        self.logit_scale = clip_model.logit_scale
        self.dtype = clip_model.dtype

        self.is_vit = isinstance(clip_model.visual, VisionTransformer)

        if self.is_vit:
            vit_width = clip_model.visual.transformer.width  # 768 for ViT-B/16
            n_layers = clip_model.visual.transformer.layers  # 12
            self.style_branch = StyleBranchViT(vit_width=vit_width, n_layers=n_layers)
            self.content_branch = ContentBranchViT(vit_width=vit_width, n_layers=n_layers)
        else:
            self.style_branch = StyleBranchRN()
            self.content_branch = ContentBranchRN()

        clip_dim = clip_model.text_projection.shape[1] if hasattr(clip_model, 'text_projection') and clip_model.text_projection is not None else 512
        self.text_adapter = TextResidualAdapter(in_dim=512, clip_dim=clip_dim)

        # Precompute frozen base text embeddings
        classnames_clean = [name.replace("_", " ") for name in classnames]
        prompts = [f"a photo of a {name}." for name in classnames_clean]
        tokenized = torch.cat([clip.tokenize(p) for p in prompts])
        device = next(clip_model.parameters()).device
        tokenized = tokenized.to(device)
        with torch.no_grad():
            t_base = clip_model.encode_text(tokenized)

        self.register_buffer("t_base", t_base)
        self.n_cls = len(classnames)

    def forward(self, image, label=None):
        # Frozen visual encoder
        image_features, data = self.image_encoder(image.type(self.dtype))
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        # Style and content representations
        u_s = self.style_branch(data).float()    # (batch, 512)
        u_c = self.content_branch(data).float()  # (batch, 512)

        # Adapted text embeddings per image
        t_base = self.t_base.float()
        t_tilde = self.text_adapter(t_base, u_c, u_s)          # (batch, n_cls, 512)
        t_tilde = t_tilde / t_tilde.norm(dim=-1, keepdim=True)  # (batch, n_cls, 512)

        # Cosine similarity logits: (batch, n_cls)
        logit_scale = self.logit_scale.exp()
        image_features_f = image_features.float()
        logits = logit_scale * torch.einsum('bd,bcd->bc', image_features_f, t_tilde)

        return logits, u_s, u_c


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

@TRAINER_REGISTRY.register()
class HSIC_Residual(TrainerX):

    def check_cfg(self, cfg):
        assert cfg.TRAINER.HSIC_RESIDUAL.PREC in ["fp16", "fp32", "amp"]

    def build_model(self):
        cfg = self.cfg
        classnames = self.dm.dataset.classnames

        print(f"Loading CLIP (backbone: {cfg.MODEL.BACKBONE.NAME})")
        clip_model = load_clip_to_cpu(cfg)

        if cfg.TRAINER.HSIC_RESIDUAL.PREC in ["fp32", "amp"]:
            clip_model.float()

        # Move CLIP to device before CustomCLIP init so encode_text runs on GPU
        # (CPU fp16 matmul is unsupported)
        clip_model.to(self.device)

        print("Building HSIC-Residual CLIP")
        self.model = CustomCLIP(cfg, classnames, clip_model)

        print("Freezing CLIP image and text encoders")
        # Only train style_branch, content_branch, text_adapter
        trainable_names = ["style_branch", "content_branch", "text_adapter"]
        for name, param in self.model.named_parameters():
            if not any(n in name for n in trainable_names):
                param.requires_grad_(False)

        enabled = {n for n, p in self.model.named_parameters() if p.requires_grad}
        print(f"Parameters to be updated: {enabled}")

        if cfg.MODEL.INIT_WEIGHTS:
            load_pretrained_weights(self.model, cfg.MODEL.INIT_WEIGHTS)

        self.model.to(self.device)

        self.optim = build_optimizer(self.model, cfg.OPTIM)
        self.sched = build_lr_scheduler(self.optim, cfg.OPTIM)
        self.register_model("hsic_residual", self.model, self.optim, self.sched)

        self.scaler = GradScaler() if cfg.TRAINER.HSIC_RESIDUAL.PREC == "amp" else None

        device_count = torch.cuda.device_count()
        if device_count > 1:
            print(f"Multiple GPUs detected (n_gpus={device_count}), using DataParallel")
            self.model = nn.DataParallel(self.model)

        self.lambda_hsic = cfg.TRAINER.HSIC_RESIDUAL.LAMBDA_HSIC
        self.gamma_gate = cfg.TRAINER.HSIC_RESIDUAL.GAMMA_GATE

    def _compute_gate_loss(self):
        """L_gate = sum_l (||a_l - 1||^2 + ||b_l - 1||^2)"""
        model = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
        branch = model.style_branch
        gate_loss = torch.tensor(0.0, device=self.device)
        for a, b in zip(branch.a, branch.b):
            gate_loss = gate_loss + (a - 1).pow(2).sum() + (b - 1).pow(2).sum()
        return gate_loss

    def forward_backward(self, batch):
        image, label = self.parse_batch_train(batch)

        model = self.model
        optim = self.optim
        scaler = self.scaler
        prec = self.cfg.TRAINER.HSIC_RESIDUAL.PREC

        if prec == "amp":
            with autocast():
                logits, u_s, u_c = model(image, label)
                cls_loss = F.cross_entropy(logits, label)
                ind_loss = compute_hsic(u_s, u_c)
                gate_loss = self._compute_gate_loss()
                total_loss = cls_loss + self.lambda_hsic * ind_loss + self.gamma_gate * gate_loss
            optim.zero_grad()
            scaler.scale(total_loss).backward()
            scaler.unscale_(optim)
            nn.utils.clip_grad_norm_(
                (p for p in model.parameters() if p.requires_grad), max_norm=1.0
            )
            scaler.step(optim)
            scaler.update()
        else:
            logits, u_s, u_c = model(image, label)
            cls_loss = F.cross_entropy(logits, label)
            ind_loss = compute_hsic(u_s, u_c)
            gate_loss = self._compute_gate_loss()
            total_loss = cls_loss + self.lambda_hsic * ind_loss + self.gamma_gate * gate_loss
            optim.zero_grad()
            total_loss.backward()
            nn.utils.clip_grad_norm_(
                (p for p in model.parameters() if p.requires_grad), max_norm=1.0
            )
            optim.step()

        loss_summary = {
            "loss": total_loss.item(),
            "cls": cls_loss.item(),
            "hsic": ind_loss.item(),
            "gate": gate_loss.item(),
        }

        if (self.batch_idx + 1) == self.num_batches:
            self.update_lr()

        return loss_summary

    def train(self):
        self.before_train()
        for self.epoch in range(self.start_epoch, self.max_epoch):
            self.before_epoch()
            self.run_epoch()
            self.after_epoch()
        self.after_train()

    def run_epoch(self):
        self.set_model_mode("train")
        losses = MetricMeter()
        batch_time = AverageMeter()
        data_time = AverageMeter()
        self.num_batches = len(self.train_loader_x)

        end = time.time()
        for self.batch_idx, batch in enumerate(self.train_loader_x):
            data_time.update(time.time() - end)
            loss_summary = self.forward_backward(batch)
            batch_time.update(time.time() - end)
            losses.update(loss_summary)

            meet_freq = (self.batch_idx + 1) % self.cfg.TRAIN.PRINT_FREQ == 0
            only_few_batches = self.num_batches < self.cfg.TRAIN.PRINT_FREQ
            if meet_freq or only_few_batches:
                nb_remain = (self.num_batches - self.batch_idx - 1) + (self.max_epoch - self.epoch - 1) * self.num_batches
                eta_seconds = batch_time.avg * nb_remain
                eta = str(datetime.timedelta(seconds=int(eta_seconds)))
                info = []
                info += [f"epoch [{self.epoch + 1}/{self.max_epoch}]"]
                info += [f"batch [{self.batch_idx + 1}/{self.num_batches}]"]
                info += [f"time {batch_time.val:.3f} ({batch_time.avg:.3f})"]
                info += [f"data {data_time.val:.3f} ({data_time.avg:.3f})"]
                info += [f"{losses}"]
                info += [f"lr {self.get_current_lr():.4e}"]
                info += [f"eta {eta}"]
                print(" ".join(info))

            n_iter = self.epoch * self.num_batches + self.batch_idx
            for name, meter in losses.meters.items():
                self.write_scalar("train/" + name, meter.avg, n_iter)
            self.write_scalar("train/lr", self.get_current_lr(), n_iter)

            end = time.time()

    def parse_batch_train(self, batch):
        input = batch["img"]
        label = batch["label"]
        input = input.to(self.device)
        label = label.to(self.device)
        return input, label

    def after_epoch(self):
        last_epoch = (self.epoch + 1) == self.max_epoch
        do_test = not self.cfg.TEST.NO_TEST
        meet_checkpoint_freq = (
            (self.epoch + 1) % self.cfg.TRAIN.CHECKPOINT_FREQ == 0
            if self.cfg.TRAIN.CHECKPOINT_FREQ > 0
            else False
        )

        if do_test:
            curr_result = self.test()
            is_best = curr_result > self.best_result
            if is_best:
                self.best_result = curr_result
                self.save_model(self.epoch, self.output_dir, model_name="model-best.pth.tar")
            self.set_model_mode("train")

        if meet_checkpoint_freq or last_epoch:
            self.save_model(self.epoch, self.output_dir)

    def save_model(self, epoch, directory, is_best=False, model_name=""):
        names = self.get_model_names()
        for name in names:
            model_dict = self._models[name].state_dict()
            optim_dict = self._optims[name].state_dict() if self._optims[name] else None
            sched_dict = self._scheds[name].state_dict() if self._scheds[name] else None
            save_checkpoint(
                {"state_dict": model_dict, "epoch": epoch + 1, "optimizer": optim_dict, "scheduler": sched_dict},
                osp.join(directory, name),
                is_best=is_best,
                model_name=model_name,
            )

    def load_model(self, directory, epoch=None):
        if not directory:
            print("Note that load_model() is skipped as no pretrained model is given")
            return

        names = self.get_model_names()
        model_file = "model-best.pth.tar"
        if epoch is not None:
            model_file = "model.pth.tar-" + str(epoch)

        for name in names:
            model_path = osp.join(directory, name, model_file)
            if not osp.exists(model_path):
                raise FileNotFoundError(f'Model not found at "{model_path}"')
            checkpoint = load_checkpoint(model_path)
            state_dict = checkpoint["state_dict"]
            epoch = checkpoint["epoch"]
            print(f'Loading weights to {name} from "{model_path}" (epoch = {epoch})')
            self._models[name].load_state_dict(state_dict, strict=False)

    @torch.no_grad()
    def test(self, split=None):
        self.set_model_mode("eval")
        self.evaluator.reset()

        if split is None:
            split = self.cfg.TEST.SPLIT

        data_loader = self.test_loader
        print(f"Evaluate on the *{split}* set")

        for batch_idx, batch in enumerate(tqdm(data_loader)):
            input, label = self.parse_batch_test(batch)
            # Call model directly to get (logits, u_s, u_c)
            with autocast():
                logits, u_s, u_c = self.model(input)
            self.evaluator.process(logits, label)

        results = self.evaluator.evaluate()
        for k, v in results.items():
            self.write_scalar(f"{split}/{k}", v, self.epoch)

        return list(results.values())[0]
