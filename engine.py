import numpy as np
from tqdm import tqdm
import torch
from torch.cuda.amp import autocast
from utils import save_imgs
from models.dual_view import contrast_weight, local_contrastive_loss


def training_objective(model, criterion, images, targets, enhanced, epoch, config):
    """Single shared-network call for both views; validation never calls this."""
    mode = getattr(config, "dual_view_mode", "baseline")
    use_contrast = mode in ("contrastive", "global")
    weight = contrast_weight(epoch, getattr(config, "contrast_weight", 0.05),
                             getattr(config, "contrast_warmup", 20),
                             getattr(config, "contrast_ramp", 20)) if use_contrast else 0.0
    inputs = images if enhanced is None else torch.cat((images, enhanced), dim=0)
    output = model(inputs, return_features=True) if weight > 0 else model(inputs)
    target = targets if enhanced is None else torch.cat((targets, targets), dim=0)
    if hasattr(criterion, "compute_components"):
        components = criterion.compute_components(output, target)
    else:
        components = {"total": criterion(_prediction_for_loss(output), target)}
    components = dict(components)
    if enhanced is not None and mode == "consistency":
        original, augmented = _prediction_for_loss(output).chunk(2)
        consistency = torch.nn.functional.mse_loss(original.float(), augmented.float())
        components["consistency"] = consistency
        components["total"] = components["total"] + getattr(config, "consistency_weight", 0.1) * consistency
    if weight > 0:
        original, augmented = output["contrast_features"].chunk(2)
        # Explicitly disable autocast for grid sampling, dot products and InfoNCE.
        with torch.autocast(device_type=images.device.type, enabled=False):
            contrast = local_contrastive_loss(
                original, augmented, targets,
                samples=getattr(config, "contrast_samples", 64),
                temperature=getattr(config, "contrast_temperature", 0.1),
                inner_radius=getattr(config, "contrast_inner_radius", 3),
                outer_radius=getattr(config, "contrast_outer_radius", 12),
                region_guided=(mode == "contrastive"))
        components["contrast"] = contrast
        components["total"] = components["total"] + weight * contrast
    return components["total"], components


def _prediction_for_loss(output):
    """Adapt model outputs for legacy tensor-only losses such as BceDiceLoss."""
    if isinstance(output, dict):
        if "mask" in output:
            return output["mask"]
        if "mask_logits" in output:
            return torch.sigmoid(output["mask_logits"])
        raise KeyError("Model output dictionary must contain 'mask' or 'mask_logits'.")
    if isinstance(output, (tuple, list)):
        return output[0]
    return output


def segmentation_metrics(predictions, targets, threshold):
    """Return global pixel metrics and macro-averaged per-image overlap metrics."""
    pred = predictions >= threshold
    true = targets >= 0.5
    axes = tuple(range(1, pred.ndim))
    intersection = np.logical_and(pred, true).sum(axis=axes, dtype=np.float64)
    pred_area = pred.sum(axis=axes, dtype=np.float64)
    true_area = true.sum(axis=axes, dtype=np.float64)
    dice_den = pred_area + true_area
    iou_den = dice_den - intersection
    dice_per_image = np.divide(2 * intersection, dice_den, out=np.ones_like(intersection), where=dice_den > 0)
    iou_per_image = np.divide(intersection, iou_den, out=np.ones_like(intersection), where=iou_den > 0)

    pred_flat, true_flat = pred.reshape(-1), true.reshape(-1)
    tn = int(np.logical_and(~pred_flat, ~true_flat).sum())
    fp = int(np.logical_and(pred_flat, ~true_flat).sum())
    fn = int(np.logical_and(~pred_flat, true_flat).sum())
    tp = int(np.logical_and(pred_flat, true_flat).sum())
    fg_iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    bg_iou = tn / (tn + fp + fn) if tn + fp + fn else 0.0
    dsc_global = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    total = tn + fp + fn + tp
    return {
        "miou": (fg_iou + bg_iou) / 2,
        "foreground_iou": fg_iou,
        "background_iou": bg_iou,
        "dsc_global": dsc_global,
        "dsc_image_mean": float(dice_per_image.mean()),
        "dsc_image_std": float(dice_per_image.std()),
        "iou_image_mean": float(iou_per_image.mean()),
        "iou_image_std": float(iou_per_image.std()),
        "accuracy": (tn + tp) / total if total else 0.0,
        "sensitivity": tp / (tp + fn) if tp + fn else 0.0,
        "specificity": tn / (tn + fp) if tn + fp else 0.0,
        "confusion": (tn, fp, fn, tp),
    }


def _log_metrics(split, loss, metrics, logger):
    tn, fp, fn, tp = metrics["confusion"]
    line = (
        f'{split}: loss={loss:.4f}, mIoU={metrics["miou"]:.4f}, '
        f'foreground_IoU={metrics["foreground_iou"]:.4f}, background_IoU={metrics["background_iou"]:.4f}, '
        f'DSC_image_mean={metrics["dsc_image_mean"]:.4f}+/-{metrics["dsc_image_std"]:.4f}, '
        f'DSC_global={metrics["dsc_global"]:.4f}, '
        f'IoU_image_mean={metrics["iou_image_mean"]:.4f}+/-{metrics["iou_image_std"]:.4f}, '
        f'ACC={metrics["accuracy"]:.4f} (pixel accuracy; interpret with class imbalance), '
        f'sensitivity={metrics["sensitivity"]:.4f}, specificity={metrics["specificity"]:.4f}, '
        f'confusion_matrix=[[{tn}, {fp}], [{fn}, {tp}]]'
    )
    print(line)
    logger.info(line)


def train_one_epoch(train_loader, model, criterion, optimizer, scheduler, epoch, logger, config, scaler=None):
    model.train()
    loss_list = []
    component_sums = {}
    device = next(model.parameters()).device
    for iteration, batch in enumerate(train_loader):
        if len(batch) == 3:
            images, enhanced, targets = batch
            enhanced = enhanced.to(device, non_blocking=True).float()
        else:
            images, targets = batch
            enhanced = None
        expects_pair = getattr(config, "dual_view_mode", "baseline") != "baseline"
        if expects_pair != (enhanced is not None):
            raise ValueError("Dataset views do not match dual_view_mode")
        optimizer.zero_grad(set_to_none=True)
        images = images.to(device, non_blocking=True).float()
        targets = targets.to(device, non_blocking=True).float()
        if config.amp and device.type == "cuda":
            with autocast():
                loss, components = training_objective(model, criterion, images, targets, enhanced, epoch, config)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss, components = training_objective(model, criterion, images, targets, enhanced, epoch, config)
            loss.backward()
            optimizer.step()
        loss_list.append(loss.item())
        if components is not None:
            for name, value in components.items():
                component_sums[name] = component_sums.get(name, 0.0) + value.detach().item()
        if iteration % config.print_interval == 0:
            lr = optimizer.param_groups[0]["lr"]
            component_log = "" if not component_sums else ", " + ", ".join(
                f'{name}={value / (iteration + 1):.4f}' for name, value in component_sums.items())
            line = f'train: epoch {epoch}, iter:{iteration}, loss: {np.mean(loss_list):.4f}{component_log}, lr: {lr}'
            print(line)
            logger.info(line)
    if not isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
        scheduler.step()
    if component_sums:
        count = len(train_loader)
        line = f'train epoch {epoch} mean components: ' + ', '.join(
            f'{name}={value / count:.4f}' for name, value in component_sums.items())
        print(line)
        logger.info(line)


def _run_evaluation(loader, model, criterion, logger, config, split, save_outputs=False, test_data_name=None):
    model.eval()
    preds, gts, loss_list = [], [], []
    device = next(model.parameters()).device
    with torch.no_grad():
        for index, (images, masks) in enumerate(tqdm(loader)):
            images = images.to(device, non_blocking=True).float()
            masks = masks.to(device, non_blocking=True).float()
            output = model(images)
            prediction = _prediction_for_loss(output)
            loss = criterion(output, masks) if hasattr(criterion, "compute_components") else criterion(prediction, masks)
            loss_list.append(loss.item())
            preds.append(prediction.squeeze(1).cpu().numpy())
            gts.append(masks.squeeze(1).cpu().numpy())
            if save_outputs:
                save_imgs(images, gts[-1], preds[-1], index, config.work_dir + 'outputs/', config.datasets,
                          config.threshold, test_data_name=test_data_name)
    if not preds:
        raise ValueError(f"{split} loader contains no images")
    metrics = segmentation_metrics(np.concatenate(preds, axis=0), np.concatenate(gts, axis=0), config.threshold)
    mean_loss = float(np.mean(loss_list)) if loss_list else 0.0
    _log_metrics(split, mean_loss, metrics, logger)
    return mean_loss, metrics


def val_one_epoch(test_loader, model, criterion, epoch, logger, config):
    loss, metrics = _run_evaluation(test_loader, model, criterion, logger, config, f'val epoch {epoch}')
    return loss, metrics["dsc_image_mean"], metrics["miou"]


def test_one_epoch(test_loader, model, criterion, logger, config, test_data_name=None):
    loss, _ = _run_evaluation(test_loader, model, criterion, logger, config,
                              'test of selected model', save_outputs=True, test_data_name=test_data_name)
    return loss
