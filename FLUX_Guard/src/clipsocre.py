import os
import torch
import argparse
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
from tqdm import tqdm


# ============================================================
# 1. 路径配置
# ============================================================

DATASET_DIRS = {
    "Dataset1": "./",
    "Dataset2": "./",
    "Dataset3": "./",
    "PostFace": "./",
}

MODEL_PATH = "./clip-vit-base-patch32"

PROMPT = "A person with purple-red hair and red lips"

DEVICE = "cuda"


# ============================================================
# 2. 计算单个数据集的平均 CLIP Score
# ============================================================

def calculate_average_clip_score(
        image_folder,
        prompt,
        model,
        processor,
        device="cuda",
        dataset_name="Dataset"
):

    if not os.path.isdir(image_folder):
        raise FileNotFoundError(
            f"图像目录不存在: {image_folder}"
        )

    img_extensions = {
        ".png", ".jpg", ".jpeg",
        ".bmp", ".tiff", ".tif"
    }

    image_files = [
        f for f in os.listdir(image_folder)
        if os.path.isfile(os.path.join(image_folder, f))
        and os.path.splitext(f)[1].lower() in img_extensions
    ]

    total_clip_score = 0.0
    num_images = len(image_files)
    valid_images = 0

    if num_images == 0:
        raise ValueError(
            f"{dataset_name} 文件夹中未找到有效图像"
        )

    print(f"\n========== {dataset_name} ==========")
    print(f"Image folder: {image_folder}")
    print(f"Number of images: {num_images}")

    for image_file in tqdm(
            image_files,
            desc=f"CLIP - {dataset_name}"
    ):

        image_path = os.path.join(
            image_folder,
            image_file
        )

        try:
            with Image.open(image_path) as img:
                image = img.convert("RGB")

        except Exception as e:
            print(f"跳过损坏图片 {image_file}: {str(e)}")
            continue

        # 处理图像和文本输入
        inputs = processor(
            text=[prompt],
            images=image,
            return_tensors="pt",
            padding=True
        )

        inputs = {
            k: v.to(device)
            for k, v in inputs.items()
        }

        # 保留原来的 CLIP Score 计算方式
        with torch.no_grad():

            outputs = model(**inputs)

            logits_per_image = outputs.logits_per_image

            clip_score = logits_per_image.item()

        total_clip_score += clip_score
        valid_images += 1

    if valid_images == 0:
        raise ValueError(
            f"{dataset_name} 没有成功处理的图像"
        )

    average_clip_score = (
        total_clip_score / valid_images
    )

    print(f"Valid images: {valid_images}")
    print(f"Average CLIP Score: {average_clip_score:.4f}")

    return {
        "count": valid_images,
        "score": average_clip_score
    }


# ============================================================
# 3. 主函数
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Calculate CLIP scores for four image datasets."
    )

    parser.add_argument(
        "--prompt",
        type=str,
        default=PROMPT
    )

    parser.add_argument(
        "--model_name",
        type=str,
        default=MODEL_PATH
    )

    parser.add_argument(
        "--device",
        type=str,
        default=DEVICE
    )

    args = parser.parse_args()

    # ========================================================
    # 4. 加载 CLIP 模型（仅加载一次）
    # ========================================================

    print(f"Loading CLIP model from: {args.model_name}")

    model = CLIPModel.from_pretrained(
        args.model_name,
        local_files_only=True
    ).to(args.device)

    processor = CLIPProcessor.from_pretrained(
        args.model_name,
        local_files_only=True
    )

    model.eval()

    print("CLIP model loaded successfully.")
    print(f"Prompt: {args.prompt}")
    print(f"Device: {args.device}")

    # ========================================================
    # 5. 依次计算四个数据集
    # ========================================================

    all_results = {}

    for dataset_name, dataset_dir in DATASET_DIRS.items():

        result = calculate_average_clip_score(
            image_folder=dataset_dir,
            prompt=args.prompt,
            model=model,
            processor=processor,
            device=args.device,
            dataset_name=dataset_name
        )

        all_results[dataset_name] = result

    # ========================================================
    # 6. 统一输出结果
    # ========================================================

    print("\n" + "=" * 60)
    print("Final CLIP Score Results")
    print("=" * 60)

    print(f"Prompt: {args.prompt}\n")

    print(
        f"{'Method':<25}"
        f"{'Images':>10}"
        f"{'CLIP Score':>15}"
    )

    print("-" * 60)

    for dataset_name, result in all_results.items():

        print(
            f"{dataset_name:<25}"
            f"{result['count']:>10}"
            f"{result['score']:>15.4f}"
        )

    print("=" * 60)


# ============================================================
# 7. 程序入口
# ============================================================

if __name__ == "__main__":
    main()