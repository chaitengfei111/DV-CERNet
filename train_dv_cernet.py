"""Independent enhanced experiment; does not edit or restart an existing run."""
import argparse
from datetime import datetime
from functools import partial
import os
from pathlib import Path
import shutil

from configs.config_setting import setting_config
from models.dv_cernet import DVCERNet
from models.dv_cernet_loss import StrongerLoss


def make_config(args):
    if (args.no_context or args.no_skip_gates or args.no_auxiliary
            or args.no_hyper_ca or args.mode != 'contrastive'):
        raise ValueError('Loss ablations keep the full architecture and default contrastive mode')
    config = setting_config()
    config.network = 'DV-CERNet_Lite' if args.lightweight else 'DV-CERNet'
    if args.lightweight:
        # Keep all functional branches, while reducing high-resolution convs
        # and the quadratic token attention cost.
        channels = (16, 24, 32, 48)
        hyper_options = {
            'hyper_embed_dim': 48,
            'hyper_heads': 4,
            'hyper_rank': 4,
            'hyper_grid_size': 8,
            'hypernet_hidden': 32,
        }
    else:
        channels = (24, 32, 48, 80)
        hyper_options = {
            'hyper_embed_dim': 64,
            'hyper_heads': 4,
            'hyper_rank': 8,
            'hyper_grid_size': 16,
            'hypernet_hidden': 64,
        }
    config.model_config = dict(config.model_config, channels=channels)
    config.lr = 3e-4
    config.weight_decay = 1e-4
    config.epochs = config.T_max = args.epochs
    config.batch_size = args.batch_size
    config.num_workers = args.workers
    config.seed = args.seed
    config.amp = not args.no_amp
    config.early_stopping_patience = 40
    config.dual_view_mode = args.mode
    config.input_size_h = config.input_size_w = args.image_size
    config.contrast_warmup = args.contrast_warmup
    config.resume = args.resume
    config.stronger_options = {
        'use_context': not args.no_context,
        'use_skip_gates': not args.no_skip_gates,
        'use_auxiliary': not args.no_auxiliary,
        'use_hyper_ca': not args.no_hyper_ca,
        **hyper_options,
    }
    config.lightweight = args.lightweight
    config.auxiliary_weight = 0.2
    config.boundary_weight = 0.05
    config.rbu_boundary_weight = 0.15
    config.reliability_weight = 0.03
    config.boundary_weight = 0.0
    config.rbu_boundary_weight = 0.0
    config.dual_view_mode = 'contrastive'
    config.loss_ablation = 'w_o_boundary'
    config.network += '_w_o_boundary'
    if args.data_root:
        config.data_path = str(Path(args.data_root).resolve())
    config.work_dir = str(Path(args.work_dir)) + os.sep if args.work_dir else (
        'results/' + config.network + '_' + config.dual_view_mode + '_'
        + datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '/')
    return config


def run(config):
    import train as trainer
    import torch
    work_dir = Path(config.work_dir)
    checkpoint_path = work_dir / 'checkpoints/latest.pth'
    if config.resume:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f'Resume checkpoint not found: {checkpoint_path}')
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        previous = checkpoint.get('training_config', {})
        for key in ('network', 'stronger_options', 'auxiliary_weight', 'boundary_weight',
                    'rbu_boundary_weight', 'reliability_weight', 'contrast_weight',
                    'dual_view_mode'):
            previous_value = previous.get(key)
            if key == 'network':
                previous_value = {
                    'RABNet_Stronger_v1_32_w_o_boundary': 'DV-CERNet_w_o_boundary',
                    'RABNet_Stronger_v1_32_Lite_w_o_boundary': 'DV-CERNet_Lite_w_o_boundary',
                }.get(previous_value, previous_value)
            if previous_value != getattr(config, key):
                raise ValueError(f'Stronger resume mismatch: {key}')
    else:
        if (work_dir / 'config.json').exists():
            raise FileExistsError(f'Existing experiment: {work_dir}; use a new directory or --resume')
        for relative in ('train_dv_cernet.py', 'train.py', 'models/dv_cernet.py',
                         'models/dv_cernet_loss.py', 'models/dv_cernet_modules.py'):
            destination = work_dir / 'source' / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(Path(__file__).resolve().parent / relative, destination)
    # Bind factories only in this interpreter, reusing the existing trainer's
    # checkpoint/RNG/dual-view implementation. Other Python processes are untouched.
    original_model, original_loss = trainer.RABNet, trainer.BceDiceLoss
    trainer.RABNet = partial(DVCERNet, **config.stronger_options)
    trainer.BceDiceLoss = partial(StrongerLoss, auxiliary_weight=config.auxiliary_weight,
                                boundary_weight=config.boundary_weight,
                                rbu_boundary_weight=config.rbu_boundary_weight,
                                reliability_weight=config.reliability_weight)
    try:
        trainer.main(config)
    finally:
        trainer.RABNet, trainer.BceDiceLoss = original_model, original_loss


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dir')
    parser.add_argument('--data-root')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--image-size', type=int, default=256)
    parser.add_argument('--contrast-warmup', type=int, default=20)
    parser.add_argument('--mode', choices=('baseline', 'supervised', 'consistency', 'global', 'contrastive'),
                        default='contrastive')
    parser.add_argument('--no-amp', action='store_true')
    parser.add_argument('--no-context', action='store_true')
    parser.add_argument('--no-skip-gates', action='store_true')
    parser.add_argument('--no-auxiliary', action='store_true')
    parser.add_argument('--no-hyper-ca', action='store_true',
                        help='Disable HyperNet-conditioned cross-attention for an ablation run')
    parser.add_argument('--lightweight', action='store_true',
                        help='Use reduced channels and 8x8 HyperCA tokens for lower Params/FLOPs')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.resume and not args.work_dir:
        parser.error('--resume requires --work-dir')
    return args


if __name__ == '__main__':
    run(make_config(parse_args()))
