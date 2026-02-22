import argparse
import torch

from dassl.utils import setup_logger, set_random_seed, collect_env_info
from dassl.config import get_cfg_default
from dassl.engine import build_trainer

# Import dassl DG datasets to trigger registration
try:
    import dassl.data.datasets.dg  # noqa: registers PACS, OfficeHome, VLCS, DigitsDG, etc.
except ImportError:
    pass

# Import cross-dataset generalization loaders (from datasets/ folder)
from datasets import oxford_pets
from datasets import oxford_flowers
from datasets import fgvc_aircraft
from datasets import dtd
from datasets import eurosat
from datasets import stanford_cars
from datasets import food101
from datasets import sun397
from datasets import caltech101
from datasets import ucf101
from datasets import imagenet
from datasets import imagenet_a
from datasets import imagenet_r
from datasets import imagenet_sketch
from datasets import imagenetv2

from trainers import hsic_residual  # noqa: registers HSIC_Residual trainer


def print_args(args, cfg):
    print("***************")
    print("** Arguments **")
    print("***************")
    for key in sorted(args.__dict__.keys()):
        print(f"{key}: {args.__dict__[key]}")
    print("************")
    print("** Config **")
    print("************")
    print(cfg)


def reset_cfg(cfg, args):
    if args.root:
        cfg.DATASET.ROOT = args.root
    if args.output_dir:
        cfg.OUTPUT_DIR = args.output_dir
    if args.resume:
        cfg.RESUME = args.resume
    if args.seed:
        cfg.SEED = args.seed
    if args.source_domains:
        cfg.DATASET.SOURCE_DOMAINS = args.source_domains
    if args.target_domains:
        cfg.DATASET.TARGET_DOMAINS = args.target_domains
    if args.transforms:
        cfg.INPUT.TRANSFORMS = args.transforms
    if args.trainer:
        cfg.TRAINER.NAME = args.trainer
    if args.backbone:
        cfg.MODEL.BACKBONE.NAME = args.backbone
    if args.head:
        cfg.MODEL.HEAD.NAME = args.head


def extend_cfg(cfg):
    """Register HSIC_Residual-specific config nodes."""
    from yacs.config import CfgNode as CN

    cfg.TRAINER.HSIC_RESIDUAL = CN()
    cfg.TRAINER.HSIC_RESIDUAL.PREC = "fp16"          # fp16 | fp32 | amp
    cfg.TRAINER.HSIC_RESIDUAL.LAMBDA_HSIC = 0.1      # weight for HSIC independence loss
    cfg.TRAINER.HSIC_RESIDUAL.GAMMA_GATE = 1e-4      # weight for gate regularization

    cfg.DATASET.SUBSAMPLE_CLASSES = "all"             # all | base | new


def setup_cfg(args):
    cfg = get_cfg_default()
    extend_cfg(cfg)

    if args.dataset_config_file:
        cfg.merge_from_file(args.dataset_config_file)
    if args.config_file:
        cfg.merge_from_file(args.config_file)

    reset_cfg(cfg, args)
    opts = [o for o in (args.opts or []) if o != "--"]
    cfg.merge_from_list(opts)
    cfg.freeze()
    return cfg


def main(args):
    cfg = setup_cfg(args)

    if cfg.SEED >= 0:
        print(f"Setting fixed seed: {cfg.SEED}")
        set_random_seed(cfg.SEED)

    setup_logger(cfg.OUTPUT_DIR)

    if torch.cuda.is_available() and cfg.USE_CUDA:
        torch.backends.cudnn.benchmark = True

    print_args(args, cfg)
    print("Collecting env info ...")
    print(f"** System info **\n{collect_env_info()}\n")

    trainer = build_trainer(cfg)

    if args.eval_only:
        trainer.load_model(args.model_dir, epoch=args.load_epoch)
        trainer.test()
        return

    if not args.no_train:
        trainer.train()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default="", help="path to dataset root")
    parser.add_argument("--output-dir", type=str, default="", help="output directory")
    parser.add_argument("--resume", type=str, default="", help="checkpoint directory to resume from")
    parser.add_argument("--seed", type=int, default=-1, help="fixed seed (positive value enables)")
    parser.add_argument("--source-domains", type=str, nargs="+", help="source domains for DG")
    parser.add_argument("--target-domains", type=str, nargs="+", help="target domains for DG")
    parser.add_argument("--transforms", type=str, nargs="+", help="data augmentation methods")
    parser.add_argument("--config-file", type=str, default="", help="path to trainer config file")
    parser.add_argument("--dataset-config-file", type=str, default="", help="path to dataset config file")
    parser.add_argument("--trainer", type=str, default="", help="trainer name")
    parser.add_argument("--backbone", type=str, default="", help="backbone name")
    parser.add_argument("--head", type=str, default="", help="head name")
    parser.add_argument("--eval-only", action="store_true", help="evaluation only mode")
    parser.add_argument("--model-dir", type=str, default="", help="model directory for eval-only")
    parser.add_argument("--load-epoch", type=int, help="load model at this epoch (eval-only)")
    parser.add_argument("--no-train", action="store_true", help="skip training")
    parser.add_argument("opts", default=None, nargs=argparse.REMAINDER, help="extra config options")
    args = parser.parse_args()
    main(args)
