# nnU-Net with a built-in uncertainty head

Two modified copies of [nnU-Net v2](https://github.com/MIC-DKFZ/nnUNet) (version 2.6.2) in which the segmentation network also predicts, for every voxel in the tumor region, how likely its own segmentation is wrong. The uncertainty comes out of the same forward pass as the segmentation; the model learns it from its own mistakes during training.

This is the uncertainty follow-up to the unified whole-brain and tumor model whose baseline results are in [unified-nnunet-brain-model](https://github.com/AndrewZhou13/unified-nnunet-brain-model).

## How the uncertainty head works

1. **One extra output channel.** The network is built with one more output channel than it has segmentation classes. That last channel is the uncertainty prediction.
2. **The target is the model's own error map.** During training, the trainer compares the predicted class with the ground truth on tumor voxels and records where they disagree. It keeps a per-case running average of this failure map across epochs (an exponential moving average), so the target reflects where the model has been consistently wrong rather than one noisy step.
3. **Extra loss terms.** On top of the usual nnU-Net Dice plus cross-entropy loss, the trainer adds up to three terms that pull the uncertainty channel toward the error map, all computed on tumor voxels only:
   - mean squared error between predicted uncertainty and error map,
   - root mean square deviation (RMSD) between the two,
   - one minus the Pearson correlation between the two.

## The two variants

CM1 is the cancer model: tumor-only segmentation. UM1 is the unified model: whole-brain structures plus tumor in one network.

| | CM1 | UM1 |
|---|---|---|
| Task | Tumor-only segmentation, BraTS-style labels 1, 2, 3 | Whole-brain structures plus tumor (label 54) |
| Network output channels | 5: 4 segmentation + 1 uncertainty | 55: 54 segmentation + 1 uncertainty |
| Deep supervision | off | on |
| Loss weights (MSE / RMSD / correlation) | 0 / 0.5 / 0.005 | 0.1 / 0.5 / 0.05 |
| Upstream nnU-Net base | commit `8c4184d4` (Aug 2025) | commit `f1851fba` (Jun 2025) |

In CM1 the MSE term is switched off, so only the RMSD and correlation terms train the uncertainty head.

Both variants train for 500 epochs with 125 training and 25 validation iterations per epoch and save a checkpoint every 20 epochs. Upstream defaults are 1000 epochs, 250 and 50 iterations, and a checkpoint every 50 epochs.

## What changed versus upstream nnU-Net

Each directory is a complete nnU-Net source tree. The edits are confined to the files below; everything else is unmodified upstream code.

**CM1**

- `CM1/nnunetv2/training/nnUNetTrainer/nnUNetTrainer.py`: uncertainty head, per-case error-map tracking, RMSD and correlation loss terms, and the hyperparameters above.
- `CM1/nnunetv2/training/loss/dice.py`: adds `WeightedMemoryEfficientSoftDiceLoss`, a per-class weighted version of nnU-Net's Dice loss.
- `CM1/nnunetv2/training/dataloading/data_loader.py`: each batch now carries the case identifiers, which the trainer needs to keep a per-case error map.
- `CM1/nnunetv2/inference/predict_from_raw_data.py`: sliding-window accumulation keeps only the first three output channels, so the uncertainty channel is not accumulated.

**UM1**

- `UM1/nnunetv2/training/nnUNetTrainer/nnUNetTrainer.py`: the same uncertainty machinery, adapted to the 54-class setting with the tumor as label 54.
- `UM1/nnunetv2/training/logging/nnunet_logger.py`: the logger accepts arbitrary metric names and adds a training and validation error-rate panel to `progress.png`.

To see the exact edits, diff a file against the same file in upstream nnU-Net at the base commit listed in the table.

## Results

`results/summary_dice.xlsx` holds per-case Dice scores for 53 validation cases plus an average row. Baseline numbers for the unified model without the uncertainty head, compared against FastSurfer on OASIS-1, LPBA40 and BraTS 2023, are in [unified-nnunet-brain-model](https://github.com/AndrewZhou13/unified-nnunet-brain-model).

## Running it

Each directory installs like upstream nnU-Net:

```
pip install -e CM1      # or UM1
```

Then follow the standard nnU-Net workflow (`nnUNetv2_plan_and_preprocess`, `nnUNetv2_train`, `nnUNetv2_predict`), documented in `CM1/readme.md` and `CM1/documentation/`. The modified trainer replaces the default `nnUNetTrainer` class, so no `-tr` flag is needed. The number of output channels is hard-coded in each trainer (5 for CM1, 55 for UM1), so each variant only fits a dataset with that label layout.

This code was written for a specific set of experiments and has not been re-run since. Treat it as research code.

## License and credit

nnU-Net is by Fabian Isensee and colleagues at the German Cancer Research Center (DKFZ) and is released under the Apache 2.0 license, which also covers this repository (see `LICENSE`). If you use this code, cite:

Isensee, F., Jaeger, P. F., Kohl, S. A. A., Petersen, J., & Maier-Hein, K. H. (2021). nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. *Nature Methods*, 18(2), 203–211.
