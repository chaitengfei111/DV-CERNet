# DV-CERNet

DV-CERNet is a skin lesion segmentation model. Its four-stage residual encoder and decoder use HGCLA for cross-stage feature fusion, DMSCE at the bottleneck, SkipGate on the decoder skip connections, and RGBR before the mask prediction head.

During training, the original and contrast-enhanced views share the same network. Evaluation uses the original view. The default training objective uses segmentation, auxiliary segmentation, reliability, and dual-view contrastive supervision. The two explicit boundary loss weights are zero. The reliability target still uses a mask-derived edge cue.

## Installation

Run the commands from the repository root. The verified environment uses Python 3.11, PyTorch 2.2.2, torchvision 0.17.2, and the CUDA 12.1 PyTorch build. The `torch` and `torchvision` wheel versions must match the selected CUDA wheel index.

```bash
conda create -n dv-cernet python=3.11 -y
conda activate dv-cernet
python -m pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -c "import torch, torchvision, cv2; print(torch.__version__, torchvision.__version__, cv2.__version__, torch.cuda.is_available())"
```

For CPU-only use, install the corresponding PyTorch and torchvision builds from the PyTorch CPU wheel index. The full-metrics scripts additionally require SciPy and THOP.

## Dataset preparation

Download the images and ground-truth masks from the official datasets. Keep the same subject splits used for the experiment being reproduced. For ISIC 2017, the training and evaluation loader expects the following structure.

```text
data/ISIC2017/
  Train/
    images/
    masks/
  Val/
    images/
    masks/
  Test/
    images/
    masks/
```

The split directory names are case-sensitive on Linux. Store each ground-truth mask as a NumPy array. For example, pair `Train/images/ISIC_0000000.jpg` with `Train/masks/ISIC_0000000_segmentation.npy`. Convert the original masks to NumPy arrays before running the commands below. Training and evaluation resize inputs to 256 × 256 by default.

## Evaluate a checkpoint on ISIC 2017

The command below uses the standard model and the included inference checkpoint. This checkpoint was saved without the training projection head.

```bash
python test.py --model models.dv_cernet:DVCERNet --checkpoint results/checkpoints/best_dice.pth --data-root data/ISIC2017 --image-size 256 --threshold 0.5 --output-dir test_results
```

The report includes metrics in `metrics.json` and `metrics.txt` under the checkpoint-specific output directory. Use `--device cpu` to evaluate without CUDA. For another checkpoint, match its model constructor settings and use the decision threshold specified by the experiment.

### ISIC 2017 checkpoint results

The command above evaluated 600 test images at a probability threshold of 0.50.
Global Dice and foreground IoU pool pixel counts across the test split. Per-image metrics average one score per test image.

| Metric | Report field | Score |
| --- | --- | ---: |
| Global Dice | `dsc_global` | 91.14% |
| Mean per-image Dice | `dsc_image_mean` | 89.89% |
| Foreground IoU | `foreground_iou` | 83.73% |
| Mean foreground/background IoU | `miou` | 89.89% |
| Pixel accuracy | `accuracy` | 96.72% |

### Full-metrics scripts

For additional metrics and model complexity on ISIC 2017, install SciPy and THOP and run the full-metrics script. It uses the dataset loader included in this repository.

```bash
python -m pip install scipy thop
python "test_full_metrics - 2017.py" --checkpoint results/checkpoints/best_dice.pth --data-root data/ISIC2017 --image-size 256 --threshold 0.5 --output-dir full_metrics_results
```

The script reports global Dice, mean per-image Dice, and multiple IoU aggregates. Match the output field to the metric definition used in the paper.

## Train DV-CERNet

```bash
python train_dv_cernet.py --data-root data/ISIC2017 --work-dir results/dv_cernet_isic2017 --epochs 200 --batch-size 4 --image-size 256 --seed 42
```

Training writes the resolved configuration, logs, and checkpoints to the given work directory. To resume, repeat the same command with `--resume`. Retain `checkpoints/latest.pth` for resuming training. The `--lightweight` flag selects a smaller configuration and requires matching constructor settings when evaluating its weights.

For a short smoke run, use a separate work directory:

```bash
python train_dv_cernet.py --data-root data/ISIC2017 --work-dir results/isic2017_smoke --epochs 2
python train_dv_cernet.py --data-root data/ISIC2017 --work-dir results/isic2017_smoke --epochs 2 --resume
```

The second command resumes from the checkpoint written by the first command. The smoke run checks data loading, model construction, checkpoint writing, and resume handling. It is not a paper result.

## Reproducibility record

The ISIC 2017 evaluation verified for this repository uses `results/checkpoints/best_dice.pth`, input size 256 × 256, and probability threshold 0.50. This evaluation checkpoint is distinct from `latest.pth`, which is retained for resuming the recorded training run. Full metrics are produced with:

```bash
python "test_full_metrics - 2017.py" --checkpoint results/checkpoints/best_dice.pth --data-root data/ISIC2017 --image-size 256 --threshold 0.50 --output-dir test_results
```

The reported global Dice is `dsc_global`; mean per-image Dice is `dsc_image_mean`. The evaluation also reports foreground IoU, mean per-image IoU, mIoU, HD95, ASSD, parameter count, and FLOPs. The captured training configuration contains a machine-specific data path. Pass `--data-root` explicitly when evaluating or training on another machine.

## License

Add the license required by the paper, the project contributors, and any reused source code before public release. Check the licenses of all upstream components and datasets before redistributing weights or sample data.

