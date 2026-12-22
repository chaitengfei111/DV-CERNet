import torch
from torch import nn
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import DataLoader
from loader import ISIC2017Loader
from models.dv_cernet_backbone import RABNet
from models.dv_cernet_base_loss import BceDiceLoss
from engine import train_one_epoch, val_one_epoch
import os
import sys
import random
import numpy as np
import argparse
import json
import shutil
from pathlib import Path
from datetime import datetime
os.environ["CUDA_VISIBLE_DEVICES"] = "0" # "0, 1, 2, 3"

from utils import get_logger, log_config_info, set_seed, get_optimizer, get_scheduler
from configs.config_setting import setting_config

import warnings
warnings.filterwarnings("ignore")


def seed_worker(worker_id):
    # Module scope is required for Windows multiprocessing (spawn).
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def inference_state(model):
    """Export ordinary RABNet weights without the training-only projection head."""
    return {key: value for key, value in model.state_dict().items()
            if not key.startswith('projection_head.')}


def main(config):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    mode = getattr(config, 'dual_view_mode', 'baseline')
    if mode not in ('baseline', 'supervised', 'consistency', 'global', 'contrastive'):
        raise ValueError(f'Unknown dual_view_mode: {mode}')
    if config.epochs < 1 or config.batch_size < 1 or config.num_workers < 0:
        raise ValueError('epochs/batch_size must be positive and workers nonnegative')
    if min(config.input_size_h, config.input_size_w) < 8:
        raise ValueError('Input dimensions must be at least 8 pixels')
    if mode in ('global', 'contrastive'):
        if config.contrastive_dim < 1 or config.contrast_samples < 1 or config.contrast_temperature <= 0:
            raise ValueError('Contrastive dimension, sample count and temperature must be positive')
        if config.contrast_weight < 0 or config.contrast_warmup < 0 or config.contrast_ramp < 0:
            raise ValueError('Contrastive weight, warmup and ramp must be nonnegative')
        if not 1 <= config.contrast_inner_radius < config.contrast_outer_radius:
            raise ValueError('Require 1 <= contrast_inner_radius < contrast_outer_radius')
    resolved_config = {name: getattr(config, name) for name in dir(config)
                       if not name.startswith('_') and not callable(getattr(config, name))}

    print('#----------Creating logger----------#')
    sys.path.append(config.work_dir + '/')
    log_dir = os.path.join(config.work_dir, 'log')
    checkpoint_dir = os.path.join(config.work_dir, 'checkpoints')
    resume_model = os.path.join(checkpoint_dir, 'latest.pth')
    outputs = os.path.join(config.work_dir, 'outputs')
    if not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir)
    if not os.path.exists(outputs):
        os.makedirs(outputs)
    config_file = Path(config.work_dir) / 'config.json'
    if config.resume:
        # Do not overwrite the original experiment configuration before validation.
        pass
    elif config_file.exists():
        raise FileExistsError(f'Experiment already exists; use --resume or a new --work-dir: {config_file}')
    else:
        config_file.write_text(json.dumps(resolved_config, indent=2, default=str), encoding='utf-8')
        source_dir = Path(config.work_dir) / 'source'
        for relative in ('train.py', 'loader.py', 'engine.py', 'utils.py',
                         'models/dv_cernet_backbone.py', 'models/dv_cernet_base_loss.py', 'models/dual_view.py',
                         'configs/config_setting.py'):
            destination = source_dir / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(Path(__file__).resolve().parent / relative, destination)

    global logger
    logger = get_logger('train', log_dir)

    log_config_info(config, logger)
    logger.info('Resolved configuration: %s', resolved_config)





    print('#----------GPU init----------#')
    set_seed(config.seed)
    if config.deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
    gpu_ids = [0]
    if device.type == 'cuda':
        torch.cuda.empty_cache()





    print('#----------Preparing dataset----------#')
    train_dataset = ISIC2017Loader(
        config.data_path, split='train', image_size=(config.input_size_h, config.input_size_w),
        augment=True, dual_view=(mode != 'baseline'),
        view_alpha=getattr(config, 'view_alpha', (0.2, 0.6)),
        clahe_clip=getattr(config, 'clahe_clip', 2.0))
    loader_generator = torch.Generator()
    loader_generator.manual_seed(config.seed)
    train_loader = DataLoader(train_dataset,
                                batch_size=config.batch_size, 
                                shuffle=True,
                                pin_memory=True,
                                num_workers=config.num_workers,
                                worker_init_fn=seed_worker,
                                generator=loader_generator)
    val_dataset = ISIC2017Loader(config.data_path, split='val', image_size=(config.input_size_h, config.input_size_w))
    val_loader = DataLoader(val_dataset,
                                batch_size=1,
                                shuffle=False,
                                pin_memory=True, 
                                num_workers=config.num_workers,
                                drop_last=True)
    print('#----------Prepareing Models----------#')
    model_cfg = config.model_config
    model = RABNet(num_classes=model_cfg['num_classes'], input_channels=model_cfg['input_channels'],
                   channels=model_cfg['channels'], contrastive_dim=(
                       config.contrastive_dim if mode in ('global', 'contrastive') else 0))
                               
    
        
    model = model.to(device)
    if device.type == 'cuda' and len(gpu_ids) > 1:
        model = torch.nn.DataParallel(model, device_ids=gpu_ids, output_device=gpu_ids[0])
    model_state = lambda: model.module if isinstance(model, torch.nn.DataParallel) else model






    print('#----------Prepareing loss, opt, sch and amp----------#')
    criterion = BceDiceLoss()
    optimizer = get_optimizer(config, model)
    scheduler = get_scheduler(config, optimizer)
    scaler = GradScaler(enabled=(config.amp and device.type == 'cuda'))






    print('#----------Set other params----------#')
    min_loss = 999
    best_dice = -1.0
    early_stopping_best = 0.0
    epochs_without_improvement = 0
    start_epoch = 1
    min_epoch = 1





    if config.resume and not os.path.exists(resume_model):
        raise FileNotFoundError(f'Resume requested but checkpoint does not exist: {resume_model}')
    if config.resume:
        print('#----------Resume Model and Other params----------#')
        checkpoint = torch.load(resume_model, map_location=torch.device('cpu'), weights_only=False)
        previous = checkpoint.get('training_config', {})
        # Changing these mid-run makes the saved optimizer/objective incomparable.
        for key in ('dual_view_mode', 'model_config', 'contrastive_dim', 'view_alpha', 'clahe_clip',
                    'contrast_weight', 'contrast_warmup', 'contrast_ramp', 'contrast_samples',
                    'contrast_temperature', 'contrast_inner_radius', 'contrast_outer_radius',
                    'consistency_weight', 'seed', 'batch_size', 'input_size_h', 'input_size_w',
                    'epochs', 'T_max', 'opt', 'sch', 'lr', 'weight_decay', 'data_path',
                    'num_workers', 'amp', 'deterministic'):
            if key in previous and previous[key] != resolved_config.get(key):
                raise ValueError(f'Resume configuration mismatch for {key}: {previous[key]} != {resolved_config.get(key)}')
        model_state().load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        saved_epoch = checkpoint['epoch']
        start_epoch += saved_epoch
        min_loss, min_epoch, loss = checkpoint['min_loss'], checkpoint['min_epoch'], checkpoint['loss']
        best_dice = checkpoint.get('best_dice', checkpoint.get('val_dice', 0.0))
        early_stopping_best = checkpoint.get('early_stopping_best', best_dice)
        epochs_without_improvement = checkpoint.get('epochs_without_improvement', 0)
        if 'scaler_state_dict' in checkpoint:
            scaler.load_state_dict(checkpoint['scaler_state_dict'])
        rng = checkpoint.get('rng_state')
        if rng:
            random.setstate(rng['python'])
            np.random.set_state(rng['numpy'])
            torch.set_rng_state(rng['torch'])
            if device.type == 'cuda' and rng.get('cuda') is not None:
                torch.cuda.set_rng_state_all(rng['cuda'])
            if rng.get('loader') is not None:
                loader_generator.set_state(rng['loader'])

        log_info = f'resuming model from {resume_model}. resume_epoch: {saved_epoch}, min_loss: {min_loss:.4f}, min_epoch: {min_epoch}, loss: {loss:.4f}'
        logger.info(log_info)





    print('#----------Training----------#')
    for epoch in range(start_epoch, config.epochs + 1):

        torch.cuda.empty_cache()

        train_one_epoch(
            train_loader,
            model,
            criterion,
            optimizer,
            scheduler,
            epoch,
            logger,
            config,
            scaler=scaler
        )

        loss, val_dice, val_miou = val_one_epoch(
                val_loader,
                model,
                criterion,
                epoch,
                logger,
                config
            )

        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(loss)


        if loss < min_loss:
            torch.save(inference_state(model_state()), os.path.join(checkpoint_dir, 'best.pth'))
            min_loss = loss
            min_epoch = epoch

        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(inference_state(model_state()), os.path.join(checkpoint_dir, 'best_dice.pth'))
        if val_dice > early_stopping_best + config.early_stopping_min_delta:
            early_stopping_best = val_dice
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        torch.save(
            {
                'epoch': epoch,
                'min_loss': min_loss,
                'min_epoch': min_epoch,
                'loss': loss,
                'val_dice': val_dice,
                'val_miou': val_miou,
                'best_dice': best_dice,
                'early_stopping_best': early_stopping_best,
                'training_config': resolved_config,
                'epochs_without_improvement': epochs_without_improvement,
                'model_state_dict': model_state().state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'scaler_state_dict': scaler.state_dict(),
                'rng_state': {
                    'python': random.getstate(),
                    'numpy': np.random.get_state(),
                    'torch': torch.get_rng_state(),
                    'cuda': torch.cuda.get_rng_state_all() if device.type == 'cuda' else None,
                    'loader': loader_generator.get_state(),
                },
            }, os.path.join(checkpoint_dir, 'latest.pth')) 

        if epochs_without_improvement >= config.early_stopping_patience:
            logger.info(f'early stopping at epoch {epoch}; best dice: {best_dice:.4f}')
            print(f'early stopping at epoch {epoch}; best dice: {best_dice:.4f}')
            break

    print(f'Training complete. Best validation image-wise DSC: {best_dice:.4f}')
    print(f'Checkpoint: {os.path.join(checkpoint_dir, "best_dice.pth")}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='RABNet original/enhanced-view segmentation training')
    parser.add_argument('--mode', choices=('baseline', 'supervised', 'consistency', 'global', 'contrastive'))
    parser.add_argument('--data-root')
    parser.add_argument('--work-dir')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--workers', type=int)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--image-size', type=int)
    parser.add_argument('--contrast-warmup', type=int)
    parser.add_argument('--contrast-ramp', type=int)
    parser.add_argument('--contrast-weight', type=float)
    parser.add_argument('--amp', action='store_true', default=None)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    config = setting_config()
    for argument, attribute in (('mode', 'dual_view_mode'), ('data_root', 'data_path'),
                                ('epochs', 'epochs'), ('batch_size', 'batch_size'),
                                ('workers', 'num_workers'), ('seed', 'seed'),
                                ('contrast_warmup', 'contrast_warmup'),
                                ('contrast_ramp', 'contrast_ramp'),
                                ('contrast_weight', 'contrast_weight'), ('amp', 'amp')):
        value = getattr(args, argument)
        if value is not None:
            setattr(config, attribute, value)
    if args.image_size is not None:
        config.input_size_h = config.input_size_w = args.image_size
    config.T_max = config.epochs
    config.resume = args.resume or config.resume
    config.work_dir = (str(Path(args.work_dir)) + os.sep if args.work_dir else
                       f'results/RABNet_{config.dual_view_mode}_{config.datasets}_'
                       + datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '/')
    if config.resume and not args.work_dir:
        parser.error('--resume requires --work-dir pointing to the existing run')
    main(config)
