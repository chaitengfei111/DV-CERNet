"""Evaluate a binary segmentation model on the ISIC2017 test split.

Example:
  python test.py --model models.dv_cernet_backbone:RABNet --checkpoint path/to/best.pth
"""
import argparse
import importlib
import importlib.util
import json
from pathlib import Path

import torch
import numpy as np
from torch.utils.data import DataLoader
from PIL import Image, ImageDraw

from loader import ISIC2017Loader


DEFAULT_DATA = Path(__file__).resolve().parent / "data" / "ISIC2017"
RUN_DIR = (
    Path(__file__).resolve().parent
    / "results"
    / "RABNet_ISIC2017_Tuesday_03_November_2026_22h_30m_24s"
)
DEFAULT_MODEL = RUN_DIR / "models" / "dv_cernet_backbone.py"
DEFAULT_CHECKPOINT = RUN_DIR / "results" / "checkpoints" / "best_dice.pth"



def load_model(spec, kwargs):
    if ":" not in spec:
        raise ValueError("--model format must be a Python file or module followed by :ClassName")
    source, class_name = spec.rsplit(":", 1)
    model_path = Path(source).expanduser()
    if model_path.suffix.lower() == ".py" or model_path.exists():
        if not model_path.is_file():
            raise FileNotFoundError(f"Model Python file not found: {model_path}")
        module_spec = importlib.util.spec_from_file_location("user_model", model_path.resolve())
        if module_spec is None or module_spec.loader is None:
            raise ImportError(f"Cannot import model file: {model_path}")
        module = importlib.util.module_from_spec(module_spec)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=f"{DEFAULT_MODEL}:RABNet", help="Python file path:class or module:class")
    parser.add_argument("--model-kwargs", default="{}", help="JSON constructor arguments")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT, help="Trained checkpoint (.pth/.pt)")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA, help="ISIC2017 root containing test/")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.5, help="Probability threshold")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "test_results", help="Base output directory; a checkpoint-specific subdirectory is created by default")
    args = parser.parse_args()
    # Keep experiment outputs isolated so separate runs cannot overwrite or mix images.
    if args.output_dir.name == "test_results":
        checkpoint_tag = args.checkpoint.parent.parent.name if args.checkpoint.parent.name in {"checkpoints", "result", "results"} else args.checkpoint.parent.name
        args.output_dir = args.output_dir / checkpoint_tag
    args.checkpoint = args.checkpoint.expanduser().resolve()
    args.model = args.model
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {args.checkpoint}")

    device = torch.device(args.device)
    data = ISIC2017Loader(args.data_root, split="test", image_size=args.image_size)
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    model = load_model(args.model, json.loads(args.model_kwargs)).to(device)
    load_weights(model, args.checkpoint, device)
    model.eval()
    print(f"Model: {Path(args.model.rsplit(':', 1)[0]).resolve()}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Test split: {args.data_root.resolve()}\test ({len(data)} images)")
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
    prediction_binary = np.asarray(predictions) >= args.threshold
    print(f"Prediction foreground fraction: {prediction_binary.mean():.6f}")
    tn, fp, fn, tp = metrics.pop("confusion")
    metrics.update({"images": len(data), "threshold": args.threshold,
                    "confusion_matrix": [[tn, fp], [fn, tp]]})
    print(json.dumps(metrics, indent=2))
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    text_report = [
        "ISIC2017 Test Evaluation Metrics",
        f"Model: {args.model}",
        f"Checkpoint: {args.checkpoint}",
        f"Data root: {args.data_root}",
        "",
    ]
    text_report.extend(f"{name}: {value}" for name, value in metrics.items())
    (args.output_dir / "metrics.txt").write_text("\n".join(text_report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
