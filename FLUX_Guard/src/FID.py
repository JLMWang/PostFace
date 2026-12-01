import argparse
import os
import numpy as np
import torch
import torchvision
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torchvision.models import inception_v3, Inception_V3_Weights
from PIL import Image, ImageOps
import glob
import random
import hashlib

_inception_model = None


def get_inception_model(device="cuda"):
    global _inception_model
    if _inception_model is None:
        weights = Inception_V3_Weights.DEFAULT

        # 构建时必须 aux_logits=True，否则 torchvision 会报错
        _inception_model = inception_v3(
            weights=weights,
            transform_input=False,
            aux_logits=True
        ).to(device)

        # 评估模式下 forward 不会返回 aux 输出
        _inception_model.eval()

        # 用 2048-d feature 替代分类 logits
        _inception_model.fc = torch.nn.Identity()

        # 可选：构建后关闭 aux 分支并释放模块，避免无意义的计算与占用
        if hasattr(_inception_model, "AuxLogits"):
            _inception_model.aux_logits = False
            _inception_model.AuxLogits = None

        param_count = sum(p.numel() for p in _inception_model.parameters())
        print(f"Inception模型加载验证：总参数数 {param_count:,}，正常约2300万")
    return _inception_model



def load_images_from_directory(directory, max_images=None, seed=42):
    image_extensions = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tiff", "*.webp"]
    image_paths = []
    for ext in image_extensions:
        image_paths.extend(glob.glob(os.path.join(directory, ext)))
        image_paths.extend(glob.glob(os.path.join(directory, ext.upper())))

    image_paths = sorted(list(set(image_paths)))

    if max_images is not None and len(image_paths) > max_images:
        rnd = random.Random(seed)
        rnd.shuffle(image_paths)
        image_paths = image_paths[:max_images]

    print(f"在目录 {directory} 中找到 {len(image_paths)} 张图像")
    return image_paths


def build_preprocess(mode="weights", input_size=299, resize_short=342):
    """
    mode:
      - weights: 使用官方 weights.transforms()
      - resize_crop: 保持比例 Resize 短边到 resize_short，再 CenterCrop 到 input_size
      - stretch: 直接拉伸到 input_size x input_size
    """
    weights = Inception_V3_Weights.DEFAULT

    if mode == "weights":
        return weights.transforms()

    if mode == "resize_crop":
        return transforms.Compose([
            transforms.Resize(resize_short, interpolation=InterpolationMode.BICUBIC, antialias=True),
            transforms.CenterCrop(input_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    if mode == "stretch":
        return transforms.Compose([
            transforms.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC, antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    raise ValueError(f"未知 preprocess_mode: {mode}")


def _index_by_basename(paths):
    mp = {}
    for p in paths:
        base = os.path.basename(p)
        if base not in mp:
            mp[base] = p
    return mp


def verify_image_pixel_diff(dir1, dir2, sample_num=10, seed=42):
    print("\n=== 【调试1：验证图像像素级差异】 ===")
    paths1 = load_images_from_directory(dir1, None, seed=seed)
    paths2 = load_images_from_directory(dir2, None, seed=seed)

    if len(paths1) == 0 or len(paths2) == 0:
        print("无可用图像样本进行像素对比")
        return

    mp1 = _index_by_basename(paths1)
    mp2 = _index_by_basename(paths2)
    common = sorted(list(set(mp1.keys()) & set(mp2.keys())))

    pairs = []
    rnd = random.Random(seed)

    if len(common) > 0:
        rnd.shuffle(common)
        common = common[:min(sample_num, len(common))]
        pairs = [(mp1[name], mp2[name]) for name in common]
        print(f"按同名文件匹配到 {len(pairs)} 对样本用于像素对比")
    else:
        rnd.shuffle(paths1)
        rnd.shuffle(paths2)
        k = min(sample_num, len(paths1), len(paths2))
        pairs = [(paths1[i], paths2[i]) for i in range(k)]
        print(f"未找到同名文件，随机配对 {len(pairs)} 对样本用于像素对比")

    resize = transforms.Resize((256, 256), interpolation=InterpolationMode.BICUBIC, antialias=True)
    total_diff = []

    for i, (p1, p2) in enumerate(pairs):
        try:
            img1 = ImageOps.exif_transpose(Image.open(p1)).convert("RGB")
            img2 = ImageOps.exif_transpose(Image.open(p2)).convert("RGB")
            img1_resized = np.array(resize(img1)).astype(np.float32) / 255.0
            img2_resized = np.array(resize(img2)).astype(np.float32) / 255.0
            pixel_diff = float(np.mean(np.abs(img1_resized - img2_resized)))
            total_diff.append(pixel_diff)
            print(f"样本{i+1}：{os.path.basename(p1)} {img1.size} vs {os.path.basename(p2)} {img2.size} → 像素均值差 {pixel_diff:.6f}")
        except Exception as e:
            print(f"样本{i+1}：加载失败 → {e}")

    if total_diff:
        print(f"\n像素差异统计：平均 {np.mean(total_diff):.6f}，最大 {np.max(total_diff):.6f}，最小 {np.min(total_diff):.6f}")
        if np.mean(total_diff) < 0.001:
            print("警告：像素平均差异很小，可能样本非常接近或样本不具代表性")


def extract_features_from_images(image_paths, model, preprocess, device="cuda", batch_size=32):
    all_features = []
    valid_count = 0
    first_batch_features = None

    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i:i + batch_size]
        batch_images = []

        for img_path in batch_paths:
            try:
                img = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")
                batch_images.append(preprocess(img))
                valid_count += 1
            except Exception as e:
                print(f"加载图像失败 {img_path}: {e}")

        if not batch_images:
            continue

        batch_tensor = torch.stack(batch_images).to(device)

        with torch.inference_mode():
            out = model(batch_tensor)

            if isinstance(out, (tuple, list)):
                out = out[0]

            features = out
            all_features.append(features.detach().cpu().numpy())

            if first_batch_features is None:
                first_batch_features = features.detach().cpu().numpy()
                if first_batch_features.shape[0] >= 2:
                    feat1 = first_batch_features[0]
                    feat2 = first_batch_features[1]
                    feat_diff = float(np.mean(np.abs(feat1 - feat2)))
                    print("\n=== 【调试2：特征有效性验证】 ===")
                    print(f"第一个图像特征均值：{np.mean(feat1):.6f}")
                    print(f"第二个图像特征均值：{np.mean(feat2):.6f}")
                    print(f"前两个图像特征均值差：{feat_diff:.6f}")
                    if feat_diff < 1e-5:
                        print("警告：前两个图像特征差异极小，可能特征提取异常或输入高度同质")

        if (i // batch_size + 1) % 10 == 0:
            print(f"已处理 {min(i + batch_size, len(image_paths))} / {len(image_paths)} 张图像")

    print(f"有效提取特征的图像数：{valid_count}")
    if all_features:
        return np.concatenate(all_features, axis=0)
    return np.array([])


def load_or_extract_features(directory, model, preprocess, device, max_images, cache_path):
    if os.path.exists(cache_path):
        print(f"发现特征缓存文件，直接加载：{cache_path}")
        data = np.load(cache_path)
        return data["features"]

    print(f"未发现缓存文件，开始提取 {directory} 的特征")
    images = load_images_from_directory(directory, max_images)
    if len(images) == 0:
        raise RuntimeError(f"目录 {directory} 无有效图像")

    features = extract_features_from_images(images, model, preprocess, device)
    if features.size == 0:
        raise RuntimeError(f"目录 {directory} 特征提取失败")

    np.savez(cache_path, features=features)
    print(f"特征已保存至缓存：{cache_path}")
    return features


def _trace_sqrt_product_psd(sigma1, sigma2, eps=1e-6):
    sigma1 = (sigma1 + sigma1.T) * 0.5
    sigma2 = (sigma2 + sigma2.T) * 0.5
    sigma1 = sigma1 + np.eye(sigma1.shape[0]) * eps
    sigma2 = sigma2 + np.eye(sigma2.shape[0]) * eps

    w1, v1 = np.linalg.eigh(sigma1)
    w1 = np.maximum(w1, eps)
    sqrt_sigma1 = (v1 * np.sqrt(w1)) @ v1.T

    A = sqrt_sigma1 @ sigma2 @ sqrt_sigma1
    A = (A + A.T) * 0.5

    wA, _ = np.linalg.eigh(A)
    wA = np.maximum(wA, eps)
    return float(np.sum(np.sqrt(wA)))


def compute_fid_score(
    dir1, dir2,
    device="cuda",
    max_images=None,
    cache_dir="/",
    preprocess_mode="weights",
    input_size=299,
    resize_short=342,
    debug_pixel_diff=True
):
    if debug_pixel_diff:
        verify_image_pixel_diff(dir1, dir2, sample_num=10)

    os.makedirs(cache_dir, exist_ok=True)

    tv_ver = getattr(torchvision, "__version__", "unknown")
    key = f"{dir1}|{max_images}|{preprocess_mode}|{input_size}|{resize_short}|{tv_ver}".encode("utf-8")
    dir1_hash = hashlib.md5(key).hexdigest()[:12]
    cache_path = os.path.join(cache_dir, f"features_{dir1_hash}.npz")

    model = get_inception_model(device)
    preprocess = build_preprocess(mode=preprocess_mode, input_size=input_size, resize_short=resize_short)

    print("\n=== 处理目录1，固定目录，支持缓存 ===")
    features1 = load_or_extract_features(dir1, model, preprocess, device, max_images, cache_path)

    print("\n=== 处理目录2，待测试目录 ===")
    images2 = load_images_from_directory(dir2, max_images)
    if len(images2) == 0:
        raise RuntimeError("目录2没有找到图像")
    features2 = extract_features_from_images(images2, model, preprocess, device)
    if features2.size == 0:
        raise RuntimeError("目录2特征提取失败")

    print(f"\n目录1特征形状: {features1.shape}")
    print(f"目录2特征形状: {features2.shape}")

    features1 = features1.astype(np.float64, copy=False)
    features2 = features2.astype(np.float64, copy=False)

    mu1 = np.mean(features1, axis=0)
    mu2 = np.mean(features2, axis=0)
    sigma1 = np.cov(features1, rowvar=False)
    sigma2 = np.cov(features2, rowvar=False)

    print("\n=== 【调试3：特征分布差值分析】 ===")
    mu_diff_l2 = float(np.linalg.norm(mu1 - mu2))
    mu_abs_diff = np.abs(mu1 - mu2)
    print(f"均值差L2范数：{mu_diff_l2:.8f}")
    print(f"均值逐维度最大差值：{float(np.max(mu_abs_diff)):.8f}")
    print(f"均值逐维度平均差值：{float(np.mean(mu_abs_diff)):.8f}")

    sigma_abs_diff = np.abs(sigma1 - sigma2)
    sigma_trace_diff = float(np.abs(np.trace(sigma1) - np.trace(sigma2)))
    print(f"协方差矩阵迹的差值：{sigma_trace_diff:.8f}")
    print(f"协方差矩阵逐元素最大差值：{float(np.max(sigma_abs_diff)):.8f}")
    print(f"协方差矩阵逐元素平均差值：{float(np.mean(sigma_abs_diff)):.8f}")

    diff = mu1 - mu2
    trace_covmean = _trace_sqrt_product_psd(sigma1, sigma2, eps=1e-6)

    fid = float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2.0 * trace_covmean)
    fid = max(fid, 0.0)

    print("\n=== 【调试4：FID原始计算值】 ===")
    print(f"FID原始值：{fid:.8f}")
    print(f"FID四舍五入：{fid:.4f}")
    return fid


def main(args):
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    print("计算目录间的FID分数")
    print(f"目录1：{args.dir1}")
    print(f"目录2：{args.dir2}")
    print(f"最大图像数：{args.max_images}")
    print(f"预处理模式：{args.preprocess_mode}")

    score = compute_fid_score(
        dir1=args.dir1,
        dir2=args.dir2,
        device=args.device,
        max_images=args.max_images,
        cache_dir=args.cache_dir,
        preprocess_mode=args.preprocess_mode,
        input_size=args.input_size,
        resize_short=args.resize_short,
        debug_pixel_diff=not args.no_pixel_debug
    )

    print("\n=== 最终结果 ===")
    print(f"FID score 4位小数：{score:.4f}")
    print(f"FID score 8位小数：{score:.8f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute FID score.")
    parser.add_argument("--dir1", type=str, default="./")
    parser.add_argument("--dir2", type=str, default="./")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--max_images", type=int, default=20000)
    parser.add_argument("--cache_dir", type=str, default="./")

    parser.add_argument("--preprocess_mode", type=str, default="weights",
                        choices=["weights", "resize_crop", "stretch"])
    parser.add_argument("--input_size", type=int, default=299)
    parser.add_argument("--resize_short", type=int, default=342)
    parser.add_argument("--no_pixel_debug", action="store_true")

    args = parser.parse_args()
    main(args)
