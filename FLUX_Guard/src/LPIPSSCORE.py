
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
LPIPS Evaluation (AlexNet)

Fixed vs. Clean Reference
Adaptive vs. Clean Reference

Pairing: Natural sorting (natsorted)
Evaluation: Dataset mean LPIPS only
Lower LPIPS indicates higher perceptual similarity.
"""

from pathlib import Path

import torch
import lpips

from PIL import Image, ImageOps
from torchvision.transforms.functional import to_tensor
from natsort import natsorted
from tqdm import tqdm


# ============================================================
# 1. Dataset paths
# ============================================================

FIXED_DIR = Path(
    "./",
)

ADAPTIVE_DIR = Path(
    "./",
)

REFERENCE_DIR = Path(
    "./"
)


# ============================================================
# 2. Evaluation settings
# ============================================================

BATCH_SIZE = 4

# Adaptive images are 256x256.
# Resize all images to the same resolution.
IMAGE_SIZE = (512, 512)

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".webp", ".tif", ".tiff"
}


# ============================================================
# 3. Device
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 60)
print("LPIPS Evaluation")
print("=" * 60)

print("Device:", DEVICE)
print("Backbone: AlexNet")
print("Evaluation size:", IMAGE_SIZE)


# ============================================================
# 4. Load LPIPS model
# ============================================================

def load_lpips():

    print("\nLoading LPIPS model...")

    loss_fn = lpips.LPIPS(
        net="alex",
        version="0.1"
    )

    loss_fn = loss_fn.to(DEVICE)
    loss_fn.eval()

    for param in loss_fn.parameters():
        param.requires_grad = False

    print("LPIPS model loaded successfully.")

    return loss_fn


# ============================================================
# 5. Get images using natural sorting
# ============================================================

def get_image_files(folder):

    if not folder.exists():
        raise FileNotFoundError(
            f"Directory not found: {folder}"
        )

    files = [
        p for p in folder.rglob("*")
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    files = natsorted(
        files,
        key=lambda p: str(p.relative_to(folder)).lower()
    )

    return files


# ============================================================
# 6. Match datasets by natural sorting
# ============================================================

def match_datasets():

    fixed_files = get_image_files(FIXED_DIR)
    adaptive_files = get_image_files(ADAPTIVE_DIR)
    reference_files = get_image_files(REFERENCE_DIR)

    print("\nDataset sizes:")
    print("Fixed:", len(fixed_files))
    print("Adaptive:", len(adaptive_files))
    print("Reference:", len(reference_files))

    if not (
        len(fixed_files)
        == len(adaptive_files)
        == len(reference_files)
    ):
        raise RuntimeError(
            "Dataset sizes are inconsistent!\n"
            f"Fixed: {len(fixed_files)}\n"
            f"Adaptive: {len(adaptive_files)}\n"
            f"Reference: {len(reference_files)}"
        )

    pairs = list(zip(
        fixed_files,
        adaptive_files,
        reference_files
    ))

    print("\nMatched image triplets:", len(pairs))

    print("\nMatching examples:")

    for i, (f, a, r) in enumerate(pairs[:5]):
        print(
            f"{i + 1}: "
            f"Fixed={f.name} | "
            f"Adaptive={a.name} | "
            f"Reference={r.name}"
        )

    print("\nAll datasets paired by natural sorting.")

    return pairs


# ============================================================
# 7. Load and preprocess image
# ============================================================

def load_image(image_path):

    with Image.open(image_path) as img:

        img = ImageOps.exif_transpose(img)
        img = img.convert("RGB")

        resampling = (
            Image.Resampling.BICUBIC
            if hasattr(Image, "Resampling")
            else Image.BICUBIC
        )

        img = img.resize(
            IMAGE_SIZE,
            resampling
        )

        tensor = to_tensor(img)

    # [0,1] -> [-1,1]
    tensor = tensor * 2.0 - 1.0

    return tensor


# ============================================================
# 8. Calculate LPIPS
# ============================================================

@torch.inference_mode()
def calculate_lpips(
    loss_fn,
    images_a,
    images_b
):

    images_a = images_a.to(DEVICE)
    images_b = images_b.to(DEVICE)

    distances = loss_fn(
        images_a,
        images_b,
        normalize=False
    )

    return distances.reshape(-1)


# ============================================================
# 9. Evaluate dataset
# ============================================================

def evaluate():

    loss_fn = load_lpips()

    pairs = match_datasets()

    fixed_total = 0.0
    adaptive_total = 0.0
    total_images = 0

    for start in tqdm(
        range(0, len(pairs), BATCH_SIZE),
        desc="Calculating LPIPS",
        ncols=100
    ):

        batch = pairs[start:start + BATCH_SIZE]

        fixed_imgs = []
        adaptive_imgs = []
        reference_imgs = []

        for fixed_path, adaptive_path, ref_path in batch:

            fixed_imgs.append(
                load_image(fixed_path)
            )

            adaptive_imgs.append(
                load_image(adaptive_path)
            )

            reference_imgs.append(
                load_image(ref_path)
            )

        fixed_batch = torch.stack(fixed_imgs)
        adaptive_batch = torch.stack(adaptive_imgs)
        reference_batch = torch.stack(reference_imgs)

        # Fixed vs. Clean
        fixed_scores = calculate_lpips(
            loss_fn,
            fixed_batch,
            reference_batch
        )

        # Adaptive vs. Clean
        adaptive_scores = calculate_lpips(
            loss_fn,
            adaptive_batch,
            reference_batch
        )

        fixed_total += fixed_scores.sum().item()
        adaptive_total += adaptive_scores.sum().item()

        total_images += len(batch)

    if total_images == 0:
        raise RuntimeError("No images available for evaluation.")

    fixed_mean = fixed_total / total_images
    adaptive_mean = adaptive_total / total_images

    # ========================================================
    # 10. Final results: mean only
    # ========================================================

    print("\n" + "=" * 60)
    print("Final LPIPS Results (AlexNet)")
    print("=" * 60)

    print("Number of images:", total_images)

    print(f"\nFixed Mean LPIPS:    {fixed_mean:.8f}")
    print(f"Adaptive Mean LPIPS: {adaptive_mean:.8f}")

    print("=" * 60)
    print("Lower LPIPS indicates higher perceptual similarity.")
    print("=" * 60)

    return fixed_mean, adaptive_mean


# ============================================================
# 11. Main
# ============================================================

if __name__ == "__main__":

    evaluate()
