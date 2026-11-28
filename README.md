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
python -m src.bina_density.train --manifest data/processed/manifest.csv --output outputs --epochs 50 --patch-size 128
```

The training command resizes each 512×512 tile to 128×128 by default. Keep the generated manifest with the experiment logs and report the official tile counts for every split.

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

The current training entry point is a lightweight custom CNN with two outputs: the required building-density regression and an auxiliary pixel-level building-mask prediction. The auxiliary loss teaches the shared visual features to distinguish labeled buildings from asphalt and other background; it does not guarantee perfect separation. Results include a training-mean baseline, validation/test MAE, RMSE, and R², mask IoU/precision/recall, run time, and the best validation checkpoint. CodeCarbon is optional and is used when installed. Pretrained ResNet18 and MobileNetV3 comparisons, ablation runs, and the final Pareto analysis remain follow-up experiments.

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
