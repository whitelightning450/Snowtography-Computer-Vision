import argparse
import csv
import json
import os

import torch
from PIL import Image
from safetensors.torch import load_file

from common import IMAGE_EXTS, build_image_index, build_model, build_transforms, predict_fraction


def main():
    parser = argparse.ArgumentParser(description="Predict snow depth for cropped stake images.")
    parser.add_argument("inputs", nargs="+", help="Image files and/or folders")
    parser.add_argument("--model-dir", default=os.path.join("output", "model"))
    parser.add_argument("--out", default=os.path.join("output", "predictions.csv"))
    args = parser.parse_args()

    with open(os.path.join(args.model_dir, "config.json")) as f:
        cfg = json.load(f)
    max_depth, unit = cfg.get("max_depth", cfg.get("max_depth_cm")), cfg.get("depth_unit", "cm")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = build_model(pretrained=False)
    model.load_state_dict(load_file(os.path.join(args.model_dir, "snow_depth.safetensors")))
    model.to(device).eval()
    transform = build_transforms(cfg["mean"], cfg["std"], train=False)

    paths = []
    for p in args.inputs:
        if os.path.isdir(p):
            for hits in build_image_index(p).values():
                paths += hits
        else:
            paths.append(p)

    rows = []
    with torch.no_grad():
        for path in sorted(paths):
            x = transform(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
            depth = predict_fraction(model, x).item() * max_depth
            rows.append((path, round(depth, 2)))
            print(f"{path}: {depth:.2f} {unit}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_name", f"predicted_snow_depth_{unit}"])
        writer.writerows(rows)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
