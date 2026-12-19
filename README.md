# Image Segmentation — U-Net forward pass in NumPy

## Problem
Show how a U-Net's encoder/decoder with skip connections works, and
measure segmentation quality (Dice/IoU) honestly at demo scale.

## Approach
- `src/unet/model.py`: im2col convolution, ReLU blocks, 2×2 max-pool,
  nearest-neighbour upsampling, skip-connection concatenation
  (1→8→16 channels, 32×32→8×8 bottleneck→32×32). Conv weights are
  **fixed seeded random features** — training them needs autograd.
  A per-pixel **logistic-regression readout** on decoder features
  (+ raw intensity) is genuinely trained by gradient descent with
  class weighting.
- `src/unet/data.py`: **synthetic** 32×32 shape masks (circles,
  rectangles) with noise and a background gradient; not real imagery.
- `src/unet/torch_model.py`: optional PyTorch U-Net, guarded, **not run**.

## How to run
```bash
pip install -r requirements.txt
python demo.py
python -m unittest discover -s tests -v
```

## Actual results (from `python demo.py`, synthetic data)
```json
{
  "dataset": "synthetic 32x32 shape masks (circles/rectangles), not real imagery",
  "train_images": 200,
  "test_images": 80,
  "stage_shapes": {
    "skip1": [
      8,
      32,
      32
    ],
    "skip2": [
      16,
      16,
      16
    ],
    "bottleneck": [
      16,
      8,
      8
    ],
    "decoder2": [
      16,
      16,
      16
    ]
  },
  "model": "numpy U-Net forward (fixed random conv features) + trained logistic readout",
  "test_dice": 0.9985,
  "test_iou": 0.997,
  "threshold_baseline_t": 0.575,
  "threshold_baseline_test_dice": 0.9963,
  "foreground_fraction_test": 0.1494,
  "chosen_threshold_from_train": 0.75,
  "per_image_test_scores": {
    "dice_min": 0.9888,
    "dice_p10": 0.9945,
    "dice_median": 1.0,
    "iou_min": 0.9778,
    "iou_median": 1.0
  }
}
```

## Limitations
- Conv filters are untrained random features; only the readout learns.
- Synthetic shapes are far easier than real (e.g. medical) segmentation.
- No augmentation, no Dice loss, single resolution, tiny channel counts.

## Scale-up requirements
PyTorch + labelled image/mask pairs, end-to-end training with
Dice+BCE loss, augmentation, validation-based threshold/model
selection, and proper held-out evaluation on real data.
