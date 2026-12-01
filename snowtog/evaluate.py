"""Benchmark a trained model: MSE, RMSE, MAE and max absolute error per split (in the labels' units)."""
import argparse
import json
import os

import pandas as pd
import torch
from PIL import Image
from safetensors.torch import load_file

from common import build_image_index, build_model, build_transforms, predict_fraction, resolve_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", default="labels.csv", help="CSV with image_name,snow_depth")
    parser.add_argument("--images", default="photos")
    parser.add_argument("--model-dir", default=os.path.join("output", "model"))
    parser.add_argument("--split", default=None,
                        help="CSV with image_name,split (default: <model-dir>/split.csv written by train.py). "
                             "Images not listed are reported as 'unseen'.")
    parser.add_argument("--out", default=os.path.join("output", "evaluation.csv"), help="Per-image results")
    args = parser.parse_args()

    with open(os.path.join(args.model_dir, "config.json")) as f:
        cfg = json.load(f)
    max_depth, unit = cfg.get("max_depth", cfg.get("max_depth_cm")), cfg.get("depth_unit", "cm")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(pretrained=False)
    model.load_state_dict(load_file(os.path.join(args.model_dir, "snow_depth.safetensors")))
    model.to(device).eval()
    transform = build_transforms(cfg["mean"], cfg["std"], train=False)

    df = pd.read_csv(args.labels)
    split_path = args.split or os.path.join(args.model_dir, "split.csv")
    if os.path.exists(split_path):
        df = df.merge(pd.read_csv(split_path), on="image_name", how="left")
        df["split"] = df["split"].fillna("unseen")
    else:
        print(f"No split file at {split_path}; reporting all images as 'unseen'.")
        df["split"] = "unseen"

    index = build_image_index(args.images)
    preds = []
    with torch.no_grad():
        for name in df["image_name"]:
            x = transform(Image.open(resolve_image(index, args.images, name)).convert("RGB")).unsqueeze(0).to(device)
            preds.append(predict_fraction(model, x).item() * max_depth)
    df["predicted"] = preds
    df["error"] = df["predicted"] - df["snow_depth"]
    df["abs_error"] = df["error"].abs()

    print(f"{'split':<8}{'n':>5}{f'MSE ({unit}^2)':>13}{f'RMSE ({unit})':>12}{f'MAE ({unit})':>11}{'max |err|':>12}")
    order = ["train", "val", "test", "unseen"]
    groups = [(s, df[df["split"] == s]) for s in order if (df["split"] == s).any()] + [("all", df)]
    for name, g in groups:
        mse = (g["error"] ** 2).mean()
        print(f"{name:<8}{len(g):>5}{mse:>13.3f}{mse ** 0.5:>12.3f}{g['abs_error'].mean():>11.3f}"
              f"{g['abs_error'].max():>12.3f}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.round(3).to_csv(args.out, index=False)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
