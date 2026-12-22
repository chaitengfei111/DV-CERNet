"""Evaluate the Baseline model on the ISIC2017 test split.

Example:
  python test_full_metrics.py --checkpoint path/to/best_dice.pth
"""
import argparse
import hashlib
import importlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import torch
import numpy as np
from torch.utils.data import DataLoader
from PIL import Image, ImageDraw

from loader import ISIC2017Loader

MODEL_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = MODEL_ROOT / "data" / "ISIC2017"
DEFAULT_MODEL = MODEL_ROOT / "models" / "dv_cernet.py"
DEFAULT_CHECKPOINT = MODEL_ROOT / "results" / "checkpoints" / "best.pth"



def load_model(spec, kwargs):
    if ":" not in spec:
        raise ValueError("--model format must be a Python file or module followed by :ClassName")
    source, class_name = spec.rsplit(":", 1)
    model_path = Path(source).expanduser()
    if model_path.suffix.lower() == ".py" or model_path.exists():
        if not model_path.is_file():
            raise FileNotFoundError(f"Model Python file not found: {model_path}")
        # Load archived models as isolated packages so relative imports resolve
        # within that experiment instead of using the active project's modules.
        model_path = model_path.resolve()
        package_name = "archived_model_" + hashlib.sha256(
            str(model_path.parent).encode()).hexdigest()[:16]
        if package_name not in sys.modules:
            package = types.ModuleType(package_name)
            package.__path__ = [str(model_path.parent)]
            sys.modules[package_name] = package
        module_name = package_name + "." + model_path.stem
        module_spec = importlib.util.spec_from_file_location(module_name, model_path)
        if module_spec is None or module_spec.loader is None:
            raise ImportError(f"Cannot import model file: {model_path}")
        module = importlib.util.module_from_spec(module_spec)
        sys.modules[module_name] = module
        module_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(source)
    model_class = getattr(module, class_name)
    return model_class(**kwargs)


def load_weights(model, path, device):
    state = torch.load(path, map_location=device, weights_only=False)
    if isinstance(state, dict):
        for key in ("state_dict", "model_state_dict", "model", "net", "weights"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break
    if not isinstance(state, dict):
        raise TypeError("Checkpoint must contain a state_dict or a supported wrapper key")
    state = {key.removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)


def checkpoint_has_projection_head(path):
    state = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(state, dict):
        for key in ("state_dict", "model_state_dict", "model", "net", "weights"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break
    if not isinstance(state, dict):
        raise TypeError("Checkpoint must contain a model state dictionary")
    return any(key.removeprefix("module.").startswith("projection_head.") for key in state)


def get_prediction(output):
    if isinstance(output, dict):
        for key in ("mask_logits", "logits", "out", "mask", "prediction"):
            if key in output:
                return output[key], key not in ("mask", "prediction")
        raise KeyError("No segmentation output key found in model output")
    if isinstance(output, (tuple, list)):
        return output[0], True
    return output, True


def segmentation_metrics(predictions, targets, threshold):
    """Same metric definitions/aggregation as engine.segmentation_metrics."""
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
        "miou": (fg_iou + bg_iou) / 2, "foreground_iou": fg_iou, "background_iou": bg_iou,
        "dsc_global": dsc_global, "dsc_image_mean": float(dice_per_image.mean()),
        "dsc_image_std": float(dice_per_image.std()), "iou_image_mean": float(iou_per_image.mean()),
        "iou_image_std": float(iou_per_image.std()), "accuracy": (tn + tp) / total if total else 0.0,
        "sensitivity": tp / (tp + fn) if tp + fn else 0.0,
        "specificity": tn / (tn + fp) if tn + fp else 0.0, "confusion": (tn, fp, fn, tp),
    }


def surface_distance_metrics(predictions, targets, threshold):
    """Per-image HD95 and ASSD in resized-image pixels, then macro average."""
    from scipy import ndimage

    pred = predictions >= threshold
    true = targets >= 0.5
    hd95_values, assd_values = [], []
    for pred_mask, true_mask in zip(pred, true):
        pred_surface = pred_mask & ~ndimage.binary_erosion(pred_mask, border_value=0)
        true_surface = true_mask & ~ndimage.binary_erosion(true_mask, border_value=0)
        if not pred_surface.any() and not true_surface.any():
            hd95_values.append(0.0)
            assd_values.append(0.0)
            continue
        if not pred_surface.any() or not true_surface.any():
            penalty = float(np.hypot(*pred_mask.shape))
            hd95_values.append(penalty)
            assd_values.append(penalty)
            continue
        distance_to_true = ndimage.distance_transform_edt(~true_surface)
        distance_to_pred = ndimage.distance_transform_edt(~pred_surface)
        pred_to_true = distance_to_true[pred_surface]
        true_to_pred = distance_to_pred[true_surface]
        hd95_values.append(float(max(np.percentile(pred_to_true, 95),
                                     np.percentile(true_to_pred, 95))))
        assd_values.append(float((pred_to_true.sum() + true_to_pred.sum()) /
                                 (pred_to_true.size + true_to_pred.size)))
    return {
        "hd95_px": float(np.mean(hd95_values)),
        "assd_px": float(np.mean(assd_values)),
        "surface_distance_images": len(hd95_values),
    }


def model_complexity(model, image_size, device):
    """Inference parameters and one-image FLOPs (2 FLOPs per MAC)."""
    total_parameters = sum(parameter.numel() for name, parameter in model.named_parameters()
                           if not name.startswith("projection_head."))
    try:
        from thop import profile
    except ImportError as error:
        raise RuntimeError("FLOPs reporting requires thop (pip install thop)") from error
    first_conv = next((module for module in model.modules()
                       if isinstance(module, torch.nn.Conv2d)), None)
    input_channels = first_conv.in_channels if first_conv is not None else 3
    sample = torch.zeros(1, input_channels, image_size, image_size, device=device)
    model.eval()
    with torch.inference_mode():
        macs, _ = profile(model, inputs=(sample,), verbose=False)
    return {
        "params_m": total_parameters / 1e6,
        "flops_g": (2.0 * macs) / 1e9,
        "complexity_input": f"1x{input_channels}x{image_size}x{image_size}",
        "flops_convention": "2 FLOPs per multiply-accumulate; inference forward only",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=None, help="Python file path:class or module:class")
    parser.add_argument("--model-kwargs", default=None, help="JSON constructor arguments; defaults to the saved training config")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT, help="Trained checkpoint (.pth/.pt)")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA, help="ISIC2017 root containing Train/, Val/, and Test/")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.50, help="Probability threshold")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "test_results", help="Base output directory; a checkpoint-specific subdirectory is created by default")
    args = parser.parse_args()
    # Keep experiment outputs isolated so separate runs cannot overwrite or mix images.
    if args.output_dir.name == "test_results":
        checkpoint_tag = args.checkpoint.parent.parent.name if args.checkpoint.parent.name in {"checkpoints", "result", "results"} else args.checkpoint.parent.name
        args.output_dir = args.output_dir / checkpoint_tag
    args.checkpoint = args.checkpoint.expanduser().resolve()
    config_path = args.checkpoint.parent.parent / "config.json"
    training_config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    model_config = training_config.get("model_config", {
        "input_channels": 3, "num_classes": 1, "channels": (24, 32, 48, 80)})
    model_kwargs = {
        **model_config,
        **training_config.get("stronger_options", {}),
        "contrastive_dim": 64,
    }
    model_kwargs["contrastive_dim"] = 64 if checkpoint_has_projection_head(args.checkpoint) else 0
    args.model = args.model or f"{DEFAULT_MODEL}:DVCERNet"
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {args.checkpoint}")

    device = torch.device(args.device)
    data = ISIC2017Loader(args.data_root, split="test", image_size=args.image_size)
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    model = load_model(args.model, json.loads(args.model_kwargs) if args.model_kwargs else model_kwargs).to(device)
    load_weights(model, args.checkpoint, device)
    model.eval()
    complexity = model_complexity(model, args.image_size, device)
    print(f"Params(M): {complexity['params_m']:.6f}")
    print(f"FLOPs(G): {complexity['flops_g']:.6f}")
    print(f"Model: {Path(args.model.rsplit(':', 1)[0]).resolve()}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Test split: {args.data_root.resolve() / 'Test'} ({len(data)} images)")
    print(f"Results: {args.output_dir.resolve()}")

    # Match engine._run_evaluation: evaluate model probabilities image-wise, then
    # use the same segmentation_metrics implementation as validation/training.
    predictions, targets = [], []
    cursor = 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for images, masks in loader:
            output = model(images.to(device))
            # train.py validation uses output["mask"] for dictionary models.
            if isinstance(output, dict) and "mask" in output:
                probabilities = output["mask"]
            else:
                prediction, is_logits = get_prediction(output)
                probabilities = prediction.sigmoid() if is_logits else prediction
            if not torch.isfinite(probabilities).all():
                raise FloatingPointError("Nonfinite Ours-2018 test prediction")
            if probabilities.ndim == 3:
                probabilities = probabilities.unsqueeze(1)
            if probabilities.shape[-2:] != masks.shape[-2:]:
                probabilities = torch.nn.functional.interpolate(
                    probabilities, size=masks.shape[-2:], mode="bilinear", align_corners=False
                )
            predictions.extend(probabilities.squeeze(1).cpu().numpy())
            targets.extend(masks.squeeze(1).cpu().numpy())
            pred = probabilities >= args.threshold
            for image, mask, pred_mask in zip(images, masks, pred.cpu()):
                # Match the dataset's displayed input (RGB) and save a labeled three-panel comparison.
                image_array = (image.permute(1, 2, 0).cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8)
                label_array = (mask[0].cpu().numpy() >= 0.5).astype(np.uint8) * 255
                pred_array = pred_mask[0].numpy().astype(np.uint8) * 255
                original = Image.fromarray(image_array, mode="RGB")
                label = Image.fromarray(label_array, mode="L").convert("RGB")
                prediction = Image.fromarray(pred_array, mode="L").convert("RGB")
                panel = Image.new("RGB", (original.width * 3, original.height + 28), "white")
                draw = ImageDraw.Draw(panel)
                draw.text((8, 6), "Original", fill="black")
                draw.text((original.width + 8, 6), "Ground Truth", fill="black")
                draw.text((original.width * 2 + 8, 6), "Prediction", fill="black")
                panel.paste(original, (0, 28))
                panel.paste(label, (original.width, 28))
                panel.paste(prediction, (original.width * 2, 28))
                panel.save(args.output_dir / f"comparison_{cursor:04d}.png")
                cursor += 1

    metrics = segmentation_metrics(np.asarray(predictions), np.asarray(targets), args.threshold)
    metrics.update(surface_distance_metrics(np.asarray(predictions), np.asarray(targets), args.threshold))
    metrics.update(complexity)
    prediction_binary = np.asarray(predictions) >= args.threshold
    print(f"Prediction foreground fraction: {prediction_binary.mean():.6f}")
    tn, fp, fn, tp = metrics.pop("confusion")
    metrics.update({"images": len(data), "threshold": args.threshold,
                    "confusion_matrix": [[tn, fp], [fn, tp]]})
    print(json.dumps(metrics, indent=2))
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    text_report = [
        "ISIC2018 Test Evaluation Metrics",
        f"Model: {args.model}",
        f"Checkpoint: {args.checkpoint}",
        f"Data root: {args.data_root}",
        "",
    ]
    text_report.extend(f"{name}: {value}" for name, value in metrics.items())
    (args.output_dir / "metrics.txt").write_text("\n".join(text_report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
