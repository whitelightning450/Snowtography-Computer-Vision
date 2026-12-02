"""Download the ImageNet-pretrained backbone once and save it into pretrained/ for offline training."""
import os

from common import HF_MODEL_ID, PRETRAINED_PATH

import timm
from safetensors.torch import save_file


def main():
    model = timm.create_model(HF_MODEL_ID, pretrained=True)
    os.makedirs(os.path.dirname(PRETRAINED_PATH), exist_ok=True)
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, PRETRAINED_PATH)
    print(f"Saved {PRETRAINED_PATH}")


if __name__ == "__main__":
    main()
