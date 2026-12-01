# Green CNN for Building Density Estimation

Starter project for estimating the percentage of a small aerial image patch covered by buildings. The target is derived from the paired building mask; roads, asphalt, parking lots, vegetation, and other non-building pixels are excluded according to that mask.

## Data layout

The WHU archive uses this layout, which is copied into `data/raw/whu/`:

```text
data/raw/whu/train/image/3087.tif
data/raw/whu/train/label/3087.tif
data/raw/whu/val/image/val_101.tif
data/raw/whu/val/label/val_101.tif
data/raw/whu/test/image/2_211.tif
data/raw/whu/test/label/2_211.tif
```

Each tile is paired with a binary raster mask. The manifest builder keeps WHU's supplied train/validation/test split and derives the density percentage from each full tile. Do not reshuffle these tiles or split neighboring tiles randomly.

## Prepare and train

From this directory, install the dependencies and run:

```bash
python -m pip install -r requirements.txt
python -m src.bina_density.prepare_data --whu-root data/raw/whu --output data/processed/manifest.csv
python -m src.bina_density.train --manifest data/processed/manifest.csv --output outputs --epochs 50 --patch-size 128 --mask-loss-weight 0.25
```

The baseline command above explicitly resizes each 512×512 tile to 128×128 and uses a mask-loss weight of 0.25. The current custom trainer defaults to 256×256 for the next resolution experiment; pass `--patch-size 128` to reproduce the baseline. Keep the generated manifest with the experiment logs and report the official tile counts for every split.

## Run inference on one image

The best validation checkpoint is saved as `outputs/own_cnn_best.pt` in PyTorch's `.pt` format. To get a density estimate and predicted building mask for one image:

```bash
python -m src.bina_density.inference --image data/raw/whu/val/image/val_101.tif
```

The same functionality is available as Python functions:

```python
from src.bina_density.inference import load_model, predict_image

model, image_size, device = load_model("outputs/own_cnn_best.pt")
density_pct, building_mask = predict_image(
    model, "data/raw/whu/val/image/val_101.tif", image_size, device
)
```

`density_pct` is the regression estimate from the model. `building_mask` is its auxiliary pixel prediction, returned at the model input resolution (128×128 by default).

The current training entry point is a lightweight custom CNN with two outputs: the required building-density regression and an auxiliary pixel-level building-mask prediction. The auxiliary loss teaches the shared visual features to distinguish labeled buildings from asphalt and other background; it does not guarantee perfect separation. Results include a training-mean baseline, validation/test MAE, RMSE, and R², mask IoU/precision/recall, run time, and the best validation checkpoint. CodeCarbon is optional and is used when installed. ImageNet-pretrained ResNet18 and MobileNetV3-Large comparison is available below.

## Evaluation results

The table reports the recorded test results for the final custom CNN experiment, the ImageNet transfer-learning models, and the mean-prediction baseline. Regression errors are in percentage points (pp). Mask metrics evaluate the auxiliary pixel classifier. Carbon emissions and training time are reported for trained models only.

| Model | Test MAE (pp) ↓ | Test RMSE (pp) ↓ | Test R² ↑ | Mask IoU ↑ | Mask precision ↑ | Mask recall ↑ | Mask pixel accuracy ↑ | Training time | CO₂e (kg) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LightweightCNN, final scheduler run | 1.485 | 2.924 | 0.942 | 0.428 | 0.556 | 0.650 | 90.34% | 20.2 min | 0.001850 |
| ResNet18, ImageNet pretrained | 1.457 | 2.797 | 0.947 | 0.290 | 0.447 | 0.453 | 87.68% | 11.9 min | 0.001085 |
| MobileNetV3-Large, ImageNet pretrained | 2.381 | 5.302 | 0.810 | 0.282 | 0.446 | 0.433 | 87.71% | 27.8 min | 0.002554 |
| Mean-prediction baseline | 12.304 | 14.314 | -0.383 | — | — | — | — | — | — |

The custom model was trained on Apple MPS; its final test evaluation ran on CPU. Its test MAE is within 15% of the best standard model (ResNet18): the limit is `1.15 × 1.457 = 1.676 pp`, and the custom model scored `1.485 pp` (**PASS**). It also satisfies the mean-baseline criterion: the limit is `0.6 × 12.304 = 7.383 pp` (**PASS**). The model therefore meets both MAE acceptance criteria.

“Mask pixel accuracy” is the fraction of mask pixels classified correctly as building or background. It is **not** an accuracy score for density regression; interpret it together with mask IoU, precision, and recall. For the final custom model, density MAE is 1.485 pp and mask pixel accuracy is 90.34%.

### Example prediction on a held-out test tile

This example uses test tile `2_211.tif` from the [WHU Building Dataset](https://gpcv.whu.edu.cn/data/building_dataset.html) and the final scheduler checkpoint. White pixels indicate buildings in the masks; the right panel overlays the model prediction in red on the source image.

![WHU test tile 2_211, its ground-truth mask, predicted building mask, and red prediction overlay](assets/inference_example/2_211_comparison.png)

| Single-tile result | Value |
| --- | ---: |
| Regression prediction | 24.47% building density |
| Mask-derived ground-truth density | 25.51% |
| Absolute regression error | 1.04 percentage points |
| Predicted mask building-pixel coverage | 27.02% |
| Mask IoU | 0.457 |
| Mask precision | 0.610 |
| Mask recall | 0.646 |
| Mask pixel accuracy | 80.43% |
| Inference device | CPU |

These are results for one test tile, not the aggregate test-set metrics above. The scalar density regressor and pixel-mask head are separate outputs, so their predicted building percentages need not be identical. The original image and predicted mask are available as [separate PNGs](assets/inference_example/2_211_original.png) and [mask PNG](assets/inference_example/2_211_mask.png).

The final custom-model metrics and acceptance calculation are recorded in `outputs/tuning/layer4_mask010_ps128_scheduler/test_evaluation.json`; the training time and emissions are in the corresponding `validation_results.json`. These output files are generated by training/evaluation and are not included in the repository by default.

## ImageNet transfer-learning comparison

Install the matching TorchVision package for the installed PyTorch version, then run both pretrained models with the same WHU manifest and split:

```bash
python -m pip install -r requirements.txt
python -m src.bina_density.train_transfer \
  --manifest data/processed/manifest.csv \
  --architecture both \
  --output outputs/transfer \
  --epochs 50 --batch-size 32 --patch-size 128 --seed 42
```

The script fine-tunes ImageNet-pretrained ResNet18 and MobileNetV3-Large. Each model uses the same density and auxiliary-mask losses as the custom CNN. Validation MAE selects the checkpoint; the test split is evaluated after training. The first run downloads the pretrained weights. Per-model checkpoints, metrics, training histories, and CodeCarbon logs go into `outputs/transfer/<architecture>/`; `outputs/transfer/model_comparison.csv` compares the two transfer models with the existing custom CNN result.

## Important project checks

- Confirm the dataset license and the course instructor's interpretation of the 2,000-image requirement before claiming compliance. Patches do not create additional independent source images.
- Review `data/processed/manifest.csv` and sample image-mask overlays before training.
- Do not use the test split to choose patch size, architecture, or hyperparameters.
- Report both patch count and unique source-scene count for each split.
- Treat density as a continuous percentage in `[0, 100]`; this is regression, not building segmentation.

## Project structure

```text
src/bina_density/prepare_data.py  Scene-level split and patch manifest creation
src/bina_density/data.py          Image/mask loading and density targets
src/bina_density/model.py         Lightweight custom CNN
src/bina_density/train.py         Training, metrics, checkpoint, optional emissions
src/bina_density/inference.py     Checkpoint loading and single-image prediction
```
