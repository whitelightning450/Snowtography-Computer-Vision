import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import timm
import torch
import torch.nn as nn
from safetensors.torch import load_file
from torchvision import transforms

MODEL_NAME = "mobilenetv3_small_100.lamb_in1k"
HF_MODEL_ID = f"hf_hub:timm/{MODEL_NAME}"
PRETRAINED_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pretrained", f"{MODEL_NAME}.safetensors")

# Stake crops are tall and narrow (~1:4), so keep that aspect instead of squashing to 224x224.
INPUT_HEIGHT = 512
INPUT_WIDTH = 128

# Units of snow_depth in labels.csv. Predictions are capped at MAX_DEPTH, so keep it above the tallest stake.
DEPTH_UNIT = "in"
MAX_DEPTH = 84.0


def build_model(pretrained: bool):
    if not pretrained:
        return timm.create_model(MODEL_NAME, pretrained=False, num_classes=1)
    if os.path.exists(PRETRAINED_PATH):
        # Offline: ImageNet weights saved by download_pretrained.py. Drop the 1000-class head.
        model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=1)
        weights = {k: v for k, v in load_file(PRETRAINED_PATH).items() if not k.startswith("classifier.")}
        missing, unexpected = model.load_state_dict(weights, strict=False)
        assert not unexpected and all(k.startswith("classifier.") for k in missing), (missing, unexpected)
        print(f"Loaded pretrained weights from {PRETRAINED_PATH}")
    else:
        print(f"{PRETRAINED_PATH} not found; downloading from Hugging Face (run download_pretrained.py to save it)")
        model = timm.create_model(HF_MODEL_ID, pretrained=True, num_classes=1)
    # Start the new regression head at sigmoid(0) = mid-range instead of a saturated random output.
    nn.init.zeros_(model.classifier.weight)
    nn.init.zeros_(model.classifier.bias)
    return model


def freeze_batchnorm(model):
    """Keep pretrained BatchNorm statistics fixed; batch stats are unreliable with small batches."""
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()


def predict_fraction(model, images):
    """Model output squashed to [0, 1]; multiply by MAX_DEPTH for depth in DEPTH_UNIT."""
    return torch.sigmoid(model(images))


IMAGE_EXTS = (".jpg", ".jpeg", ".png")


def build_image_index(img_dir):
    """Map each image filename under img_dir (any subfolder depth) to its full path."""
    index = {}
    for dirpath, _, files in os.walk(img_dir):
        for f in files:
            if f.lower().endswith(IMAGE_EXTS):
                index.setdefault(f, []).append(os.path.join(dirpath, f))
    return index


def resolve_image(index, img_dir, name):
    """Full path for a labels.csv image_name: a path relative to img_dir, or a bare filename
    looked up in index (must match exactly one file)."""
    path = os.path.join(img_dir, name)
    if os.path.exists(path):
        return path
    hits = index.get(os.path.basename(name), [])
    if len(hits) == 1:
        return hits[0]
    if not hits:
        raise FileNotFoundError(f"{name} not found under {img_dir}")
    raise ValueError(f"{name} matches {len(hits)} files under {img_dir}: {hits}")


def build_transforms(mean, std, train: bool):
    steps = [transforms.Resize((INPUT_HEIGHT, INPUT_WIDTH))]
    if train:
        # No flips or random crops: they would change or remove the stake reading.
        steps.append(transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.02))
    steps += [transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)]
    return transforms.Compose(steps)
