import argparse
import json
import math
import os
import re

import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image
from safetensors.torch import save_file
from torch.utils.data import DataLoader, Dataset

from common import (DEPTH_UNIT, INPUT_HEIGHT, INPUT_WIDTH, MAX_DEPTH, MODEL_NAME, build_image_index, build_model,
                    build_transforms, freeze_batchnorm, predict_fraction, resolve_image)


# Filenames look like stake28_cam2830_11_2021_12_08.jpg
DATE_RE = r"(?<!\d)(\d{4}_\d{2}_\d{2})(?!\d)"
GROUP_PATTERNS = {"stake": r"(stake\d+)", "camera": r"(cam\d+)", "date": DATE_RE}


def parse_dates(names):
    """Dates from filenames, or None if any filename lacks a YYYY_MM_DD date."""
    found = names.str.extract(DATE_RE, expand=False)
    if found.isna().any():
        return None
    return pd.to_datetime(found, format="%Y_%m_%d")


def winter_of(dates):
    """Winter season label; seasons run Jul-Jun, so 2021-12-08 and 2022-03-01 are both '2021-2022'."""
    start = dates.dt.year - (dates.dt.month < 7).astype(int)
    return start.astype(str) + "-" + (start + 1).astype(str)


def group_ids(df, split_by, group_regex):
    if split_by == "winter" and not group_regex:
        dates = parse_dates(df["image_name"])
        if dates is None:
            raise ValueError("--split-by winter needs a YYYY_MM_DD date in every filename")
        return winter_of(dates)
    pattern = re.compile(group_regex or GROUP_PATTERNS[split_by])
    matches = df["image_name"].map(pattern.search)
    bad = df["image_name"][matches.isna()]
    if len(bad):
        raise ValueError(f"{len(bad)} filenames don't match {pattern.pattern!r} for --split-by {split_by}, "
                         f"e.g. {bad.iloc[0]}")
    return matches.map(lambda m: m.group(1))


def choose_test(df, args, gen):
    """Boolean mask of test rows. Group splits keep each stake/camera/date/winter entirely on one side."""
    if args.split_by == "random":
        if args.test_group:
            raise ValueError("--test-group needs a group split (--split-by stake, camera, date or winter)")
        mask = pd.Series(False, index=df.index)
        n_test = int(len(df) * args.test_frac)
        mask.iloc[torch.randperm(len(df), generator=gen)[:n_test].tolist()] = True
        return mask

    groups = group_ids(df, args.split_by, args.group_regex)
    unique = sorted(groups.unique())
    print(f"{args.split_by} groups: {unique}")
    if args.test_group:
        test = set(args.test_group.split(","))
        unknown = test - set(unique)
        if unknown:
            raise ValueError(f"--test-group {sorted(unknown)} not found; available: {unique}")
    else:
        n_test = math.ceil(len(unique) * args.test_frac) if args.test_frac > 0 and len(unique) >= 2 else 0
        perm = torch.randperm(len(unique), generator=gen).tolist()
        test = {unique[i] for i in perm[:n_test]}
    print(f"Test {args.split_by}: {sorted(test) if test else 'none'}")
    return groups.isin(test)


def choose_val(train_df, val_frac, gen):
    """Boolean mask (over train_df) of validation rows, used only to pick the best epoch.

    Holds out whole calendar weeks spread across the season, so validation images aren't
    near-duplicates of training hours. Falls back to random images if filenames have no dates.
    """
    mask = pd.Series(False, index=train_df.index)
    if val_frac <= 0 or len(train_df) < 2:
        return mask
    dates = parse_dates(train_df["image_name"])
    if dates is None:
        n_val = min(max(1, round(len(train_df) * val_frac)), len(train_df) - 1)
        mask.iloc[torch.randperm(len(train_df), generator=gen)[:n_val].tolist()] = True
        return mask
    weeks = dates.dt.strftime("%G-%V")
    unique = sorted(weeks.unique())
    n_val = min(round(len(unique) * val_frac), len(unique) - 1)
    perm = torch.randperm(len(unique), generator=gen).tolist()
    return weeks.isin({unique[i] for i in perm[:n_val]})


class SnowStakeDataset(Dataset):
    def __init__(self, df, img_dir, transform):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.index = build_image_index(img_dir)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(resolve_image(self.index, self.img_dir, row["image_name"])).convert("RGB")
        target = torch.tensor([row["snow_depth"] / MAX_DEPTH], dtype=torch.float32)
        return self.transform(image), target


def run_epoch(model, loader, criterion, device, optimizer=None, train_bn=False, scheduler=None):
    model.train(optimizer is not None)
    if optimizer is not None and not train_bn:
        freeze_batchnorm(model)
    total, count = 0.0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for images, targets in loader:
            images, targets = images.to(device), targets.to(device)
            loss = criterion(predict_fraction(model, images), targets)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
            total += loss.item() * len(images)
            count += len(images)
    return total / count


def main():
    parser = argparse.ArgumentParser(description="Train a snow depth regression model on cropped stake images.")
    parser.add_argument("--labels", default="labels.csv")
    parser.add_argument("--images", default="photos")
    parser.add_argument("--out", default=os.path.join("output", "model"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--split-by", choices=["random", "stake", "camera", "date", "winter"], default="random",
                        help="How to pick test images: random images, or whole stakes/cameras/days/winters")
    parser.add_argument("--test-group", default=None,
                        help="Comma-separated group(s) to hold out as test, e.g. 2022-2023 or cam2830 "
                             "(default: random groups, --test-frac of them)")
    parser.add_argument("--test-frac", type=float, default=0.2,
                        help="Fraction of images (random) or groups held out for testing when --test-group is unset")
    parser.add_argument("--val-frac", type=float, default=0.2,
                        help="Fraction of the remaining weeks (or images, if no dates) used to pick the best epoch")
    parser.add_argument("--group-regex", default=None,
                        help="Override the filename regex used by --split-by (first capture group = group id)")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--train-bn", action="store_true",
                        help="Update BatchNorm statistics (only worth it with large batches/datasets)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    model = build_model(pretrained=True).to(device)
    cfg = timm.data.resolve_model_data_config(model)
    mean, std = list(cfg["mean"]), list(cfg["std"])

    df = pd.read_csv(args.labels)
    gen = torch.Generator().manual_seed(args.seed)
    is_test = choose_test(df, args, gen)
    rest = df[~is_test]
    is_val = choose_val(rest, args.val_frac, gen)
    train_df, val_df, test_df = rest[~is_val], rest[is_val], df[is_test]
    if train_df.empty:
        raise ValueError("No training images left after the test/validation split")
    print(f"Train: {len(train_df)}  Val: {len(val_df)}  Test: {len(test_df)}  (test is only used by evaluate.py)")
    if val_df.empty:
        print("No validation images: the best epoch is picked by training loss.")

    os.makedirs(args.out, exist_ok=True)
    split = pd.concat([train_df.assign(split="train"), val_df.assign(split="val"), test_df.assign(split="test")])
    split[["image_name", "split"]].to_csv(os.path.join(args.out, "split.csv"), index=False)

    train_loader = DataLoader(SnowStakeDataset(train_df, args.images, build_transforms(mean, std, train=True)),
                              batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = None
    if not val_df.empty:
        val_loader = DataLoader(SnowStakeDataset(val_df, args.images, build_transforms(mean, std, train=False)),
                                batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    # Short warmup then cosine decay; avoids early large steps that can saturate the sigmoid output.
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, pct_start=0.1,
                                                    total_steps=args.epochs * len(train_loader))

    weights_path = os.path.join(args.out, "snow_depth.safetensors")
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, criterion, device, optimizer, args.train_bn, scheduler)
        score = train_loss
        msg = f"Epoch {epoch:3d}  train RMSE {train_loss ** 0.5 * MAX_DEPTH:.2f} {DEPTH_UNIT}"
        if val_loader is not None:
            score = run_epoch(model, val_loader, criterion, device)
            msg += f"  val RMSE {score ** 0.5 * MAX_DEPTH:.2f} {DEPTH_UNIT}"
        if score < best:
            best = score
            save_file({k: v.contiguous().cpu() for k, v in model.state_dict().items()}, weights_path)
            msg += "  (saved)"
        print(msg)

    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump({"model_name": MODEL_NAME, "max_depth": MAX_DEPTH, "depth_unit": DEPTH_UNIT, "mean": mean, "std": std,
                   "input_height": INPUT_HEIGHT, "input_width": INPUT_WIDTH}, f, indent=2)
    print(f"Best weights: {weights_path}")


if __name__ == "__main__":
    main()
