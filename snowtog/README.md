# snowtog

Estimates snow depth (inches) from cropped snow stake photos using a pretrained
Hugging Face CNN (`timm/mobilenetv3_small_100.lamb_in1k`) with a 1-output regression head.

## Layout

- `photos/` - cropped stake images (one stake per image)
- `labels.csv` - `image_name,snow_depth` (depth in inches, e.g. `27.5`). `image_name` is the photo
  filename; it's located anywhere under `--images`, so photos can live in nested subfolders
  (e.g. `photos/site_a/...`) and labels don't need paths
- `pretrained/` - ImageNet weights saved by `download_pretrained.py` (used for offline training)
- `train.py` - fine-tunes the model, saves best weights + train/val/test split to `output/model/`
- `evaluate.py` - benchmark: MSE, RMSE, MAE, max abs error per split, per-image `output/evaluation.csv`
- `predict.py` - predicts depth for images or folders, writes `output/predictions.csv`
- `scripts/run_snowtog.slurm` - example Slurm job for an HPC cluster (train + evaluate several folds);
  edit the `#SBATCH` account/partition lines and `module load` for your site
- `output/` - everything the scripts write (models, CSVs, Slurm logs)
- `common.py` - shared model/transform settings (model name, input size, max depth)
- `environment.yml` - conda environment

## Setup

```
conda env create -f environment.yml
conda activate snowtog
python download_pretrained.py
```

`download_pretrained.py` needs internet once. After that, training loads
`pretrained/mobilenetv3_small_100.lamb_in1k.safetensors` and never contacts Hugging Face,
so you can copy the whole folder (including `pretrained/`) to a machine without internet.

`environment.yml` pins torch/torchvision and installs CUDA 13 wheels. If a machine's NVIDIA
driver is older (`nvidia-smi` shows the max CUDA version), change `cu130` to `cu128` or `cu126`.

## Run

```
python train.py
python evaluate.py
python predict.py photos
```

Useful options: `train.py --epochs 50 --batch-size 32 --lr 1e-4 --num-workers 4`.
`--lr` is the peak learning rate: training warms up over the first 10% of steps, then decays,
with gradient clipping, so very short runs (under ~10 epochs) converge slowly.
`train.py` writes the train/val/test assignment to `output/model/split.csv`, and `evaluate.py` reports
each split (and any labeled images not in the split as `unseen`). To score a separate held-out
set: `python evaluate.py --labels test.csv --images test_photos`.
BatchNorm statistics are frozen by default (better for small datasets); pass `--train-bn`
once you have a large dataset and batch size.

### Train / validation / test

- **train**: images the model learns from.
- **val**: used only to pick the best epoch (the checkpoint saved to `output/model/`). Whole calendar
  weeks are held out (`--val-frac`, default 20% of weeks) so val images aren't near-duplicates
  of training hours.
- **test**: never touched by `train.py`; only `evaluate.py` scores it. Chosen by `--split-by`.

`--split-by` options (groups are read from filenames like `stake28_cam2830_11_2021_12_08.jpg`):

- `random` (default): random images (`--test-frac`, default 20%). Optimistic with hourly data.
- `winter`: whole seasons, Jul-Jun (`2021-2022`, `2022-2023`, ...).
- `camera`: whole cameras (`cam2830`, ...).
- `stake`: whole stakes (`stake28`, ...).
- `date`: whole days (`2021_12_08`, ...).

`--test-group` picks which group(s) to hold out (comma-separated); otherwise `--test-frac` of
the groups are picked at random. `--group-regex` overrides the filename pattern (first capture
group = group id).

Example evaluation: hold out each winter and each camera in turn:

```
python train.py --split-by winter --test-group 2022-2023 --out output/model_w1
python evaluate.py --model-dir output/model_w1 --out output/eval_w1.csv
python train.py --split-by winter --test-group 2021-2022 --out output/model_w2
python evaluate.py --model-dir output/model_w2 --out output/eval_w2.csv

python train.py --split-by camera --test-group cam2830 --out output/model_c1
python evaluate.py --model-dir output/model_c1 --out output/eval_c1.csv
```

With many cameras/sites, `--split-by camera --test-frac 0.2` gives a stable held-out set.

## Adding data

Drop new cropped stake images into `photos/` and add a row per image to `labels.csv`.
Units are set by `DEPTH_UNIT` (`in`) in `common.py`, and predictions are capped at `MAX_DEPTH`
(84 in, above the tallest 6 ft stake); raise it if taller stakes are added. Retrain after
changing either.

##

“This material is based upon work supported by the U.S. Geological Survey under Grant/Cooperative Agreement No. G21AP10623-05.”