import os
import numpy as np
from PIL import Image
from tqdm import tqdm
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage import img_as_float
from natsort import natsorted  # 用于自然排序（处理数字文件名）

# ===================== 核心配置 =====================
ORIGINAL_DIR = "./"  # 原始图像文件夹
ADVERSARIAL_DIR = "./"  # 对抗图像文件夹
RESULT_SAVE_PATH = "./"  # 结果保存路径
SUPPORTED_EXT = ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff']
GRAYSCALE = False  # False=彩色图，True=灰度图


FIXED_SIZE = (256, 256)  # 固定尺寸：(宽度, 高度)
RESIZE_INTERP = Image.LANCZOS  # 高质量插值方式


# ====================================================

def get_sorted_image_paths(folder_dir):
    """获取文件夹下按自然顺序排序的图像路径列表"""
    img_paths = []
    if not os.path.exists(folder_dir):
        print(f"❌ 文件夹不存在：{folder_dir}")
        return img_paths

    # 遍历文件夹，筛选支持的格式
    for fname in os.listdir(folder_dir):
        ext = os.path.splitext(fname)[1].lower()
        if ext in SUPPORTED_EXT:
            img_paths.append(os.path.join(folder_dir, fname))

    # 自然排序（处理如 1.jpg, 2.jpg, 10.jpg 而非 1.jpg, 10.jpg, 2.jpg）
    img_paths = natsorted(img_paths)
    return img_paths


def load_and_resize_image(img_path):
    """加载图像并调整为256×256尺寸"""
    try:
        img = Image.open(img_path)
        if GRAYSCALE:
            img = img.convert('L')
        else:
            img = img.convert('RGB')

        # 统一调整为256×256
        if img.size != FIXED_SIZE:
            img = img.resize(FIXED_SIZE, RESIZE_INTERP)

        return img_as_float(np.array(img))
    except:
        return None


def calculate_metrics(original_img, adversarial_img):
    """计算PSNR和SSIM"""
    try:
        psnr_val = psnr(original_img, adversarial_img, data_range=1.0)
        if GRAYSCALE:
            ssim_val = ssim(original_img, adversarial_img, data_range=1.0)
        else:
            ssim_val = ssim(original_img, adversarial_img, data_range=1.0, channel_axis=-1)
        return psnr_val, ssim_val
    except:
        return None, None


def main():
    # 获取排序后的图像路径列表
    original_paths = get_sorted_image_paths(ORIGINAL_DIR)
    adversarial_paths = get_sorted_image_paths(ADVERSARIAL_DIR)

    # 取两个列表中较短的长度作为配对数量
    pair_count = min(len(original_paths), len(adversarial_paths))
    if pair_count == 0:
        print("PSNR均值: NaN")
        print("SSIM均值: NaN")
        return

    psnr_list = []
    ssim_list = []

    # 按顺序一对一计算
    for i in tqdm(range(pair_count), desc="计算中", leave=False):
        original_img = load_and_resize_image(original_paths[i])
        adversarial_img = load_and_resize_image(adversarial_paths[i])

        if original_img is None or adversarial_img is None:
            continue

        p, s = calculate_metrics(original_img, adversarial_img)
        if p is not None and s is not None:
            psnr_list.append(p)
            ssim_list.append(s)

    # 仅输出最终核心结果
    if len(psnr_list) > 0 and len(ssim_list) > 0:
        psnr_mean = np.mean(psnr_list).round(4)
        ssim_mean = np.mean(ssim_list).round(4)

        # 仅打印最终结果
        print(f"PSNR均值: {psnr_mean}")
        print(f"SSIM均值: {ssim_mean}")

        # 保存结果到文件
        with open(RESULT_SAVE_PATH, 'w', encoding='utf-8') as f:
            f.write(f"PSNR均值: {psnr_mean}\n")
            f.write(f"SSIM均值: {ssim_mean}\n")
            f.write(f"总配对数: {pair_count}\n")
            f.write(f"有效计算图像数: {len(psnr_list)}\n")
    else:
        print("PSNR均值: NaN")
        print("SSIM均值: NaN")


if __name__ == "__main__":
    np.random.seed(42)
    main()