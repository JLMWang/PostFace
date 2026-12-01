
import os
import re
import gc
import torch
import numpy as np
import random

from PIL import Image
from torchvision import transforms
import torch.nn.functional as F
from tqdm import tqdm

from fr_model import IRSE_50, MobileFaceNet, IR_152, InceptionResnetV1


# ============================================================
# 1. 路径配置：直接在这里填写，不需要统一目录结构
# ============================================================

# -------------------- 四个 Gallery 路径 --------------------
# 每个文件夹包含 000.png（真实目标）和其他干扰身份

GALLERY_DIRS = {

    'target1': r'./',

    'target2': r'./',

    'target3': r'./',

    'target4': r'./',

}


# -------------------- 四个模型对应的对抗样本路径 --------------------
# 每个路径独立填写，不要求统一目录结构

ADV_DIRS = {

    'IR152': {

        'target1': r'./',

        'target2': r'./',

        'target3': r'./',

        'target4': r'./',

    },

    'IRSE50': {

        'target1': r'./',

        'target2': r'./',

        'target3': r'./',

        'target4': r'./',

    },

    'MobileFace': {

        'target1': r'./',

        'target2': r'./',

        'target3': r'./',

        'target4': r'./',

    },

    'FaceNet': {

        'target1': r'./',

        'target2': r'./',

        'target3': r'./',

        'target4': r'./',

    }

}


# ============================================================
# 2. 实验配置
# ============================================================

device = torch.device(
    'cuda' if torch.cuda.is_available() else 'cpu'
)

MODEL_NAMES = [
    'IR152',
    'IRSE50',
    'MobileFace',
    'FaceNet'
]

TARGET_NAMES = [
    'target1',
    'target2',
    'target3',
    'target4'
]

# Gallery 中真实目标的文件名
TARGET_FILENAME = '000.png'

# 模型权重
MODEL_PATHS = {

    'IRSE50':
        './irse50.pth',

    'MobileFace':
        './mobile_face.pth',

    'IR152':
        './ir152.pth',

    'FaceNet':
        './facenet.pth'

}

# 批处理大小
BATCH_SIZE = 32

# 图像格式
IMAGE_EXTENSIONS = (
    '.jpg', '.jpeg', '.png', '.bmp'
)


# ============================================================
# 3. 随机种子
# ============================================================

def setup_seed(seed=42):

    torch.manual_seed(seed)

    torch.cuda.manual_seed_all(seed)

    np.random.seed(seed)

    random.seed(seed)


# ============================================================
# 4. 自然排序
# ============================================================

def natural_sort_key(s):

    return [
        int(text) if text.isdigit() else text.lower()
        for text in re.split(r'([0-9]+)', s)
    ]


# ============================================================
# 5. 获取文件夹内所有图像
# ============================================================

def get_image_paths(folder):

    image_paths = []

    if not os.path.isdir(folder):

        return image_paths

    for filename in os.listdir(folder):

        if filename.lower().endswith(IMAGE_EXTENSIONS):

            path = os.path.join(folder, filename)

            if os.path.isfile(path):

                image_paths.append(
                    os.path.abspath(path)
                )

    return sorted(
        image_paths,
        key=lambda x: natural_sort_key(
            os.path.basename(x)
        )
    )


# ============================================================
# 6. 加载人脸识别模型
# ============================================================

def get_fr_model(name):

    print(f'\n正在加载模型: {name}')

    if name == 'IRSE50':

        model = IRSE_50()

    elif name == 'MobileFace':

        model = MobileFaceNet(512)

    elif name == 'IR152':

        model = IR_152([112, 112])

    elif name == 'FaceNet':

        model = InceptionResnetV1(
            num_classes=8631
        )

    else:

        raise ValueError(
            f'无效模型名称: {name}'
        )

    checkpoint = torch.load(
        MODEL_PATHS[name],
        map_location='cpu'
    )

    # 兼容不同 checkpoint 格式
    if isinstance(checkpoint, dict):

        if 'state_dict' in checkpoint:

            checkpoint = checkpoint['state_dict']

        elif 'model_state_dict' in checkpoint:

            checkpoint = checkpoint['model_state_dict']

    # 去除 DataParallel 前缀
    new_state_dict = {}

    for k, v in checkpoint.items():

        if k.startswith('module.'):

            k = k[7:]

        new_state_dict[k] = v

    model.load_state_dict(
        new_state_dict,
        strict=True
    )

    model.eval()

    for param in model.parameters():

        param.requires_grad = False

    model = model.to(device)

    print(f'{name} 加载成功')

    return model


# ============================================================
# 7. 获取模型输入尺寸
# ============================================================

def get_input_size(model):

    if isinstance(model, InceptionResnetV1):

        return (160, 160)

    return (112, 112)


# ============================================================
# 8. 图像预处理
# ============================================================

transform = transforms.Compose([

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )

])


# ============================================================
# 9. 批量提取人脸身份特征
# ============================================================

def extract_features(
    image_paths,
    model,
    desc='Extracting'
):

    input_size = get_input_size(model)

    valid_paths = []

    feature_list = []

    failed_paths = []

    for start in tqdm(
        range(0, len(image_paths), BATCH_SIZE),
        desc=desc
    ):

        batch_paths = image_paths[
            start:start + BATCH_SIZE
        ]

        batch_images = []

        current_paths = []

        # ----------------------------------------
        # 读取图像
        # ----------------------------------------

        for path in batch_paths:

            try:

                with Image.open(path) as img:

                    img = img.convert('RGB')

                    img_tensor = transform(img)

                batch_images.append(img_tensor)

                current_paths.append(path)

            except Exception as e:

                print(
                    f'\n[图像读取失败] {path}: {e}'
                )

                failed_paths.append(path)

        if not batch_images:

            continue

        batch_tensor = torch.stack(
            batch_images
        ).to(device)

        # ----------------------------------------
        # 批量特征提取
        # ----------------------------------------

        with torch.inference_mode():

            batch_tensor = F.interpolate(
                batch_tensor,
                size=input_size,
                mode='bilinear',
                align_corners=True
            )

            features = model(batch_tensor)

            if isinstance(features, (tuple, list)):

                features = features[0]

            if isinstance(features, dict):

                features = features.get(
                    'embedding',
                    features.get('features')
                )

            if not isinstance(features, torch.Tensor):

                raise RuntimeError(
                    '模型没有返回有效的特征 Tensor'
                )

            features = features.reshape(
                features.shape[0], -1
            )

            # L2 归一化
            features = F.normalize(
                features,
                p=2,
                dim=1
            )

        valid_paths.extend(current_paths)

        feature_list.append(
            features.cpu()
        )

    if not feature_list:

        return [], None, failed_paths

    all_features = torch.cat(
        feature_list,
        dim=0
    )

    return (
        valid_paths,
        all_features,
        failed_paths
    )


# ============================================================
# 10. 单组实验：Rank-1 / Rank-5
# ============================================================

def evaluate_one_identity(
    model_name,
    target_name,
    gallery_dir,
    adv_dir,
    model
):

    print('\n' + '=' * 75)

    print(
        f'评估模型: {model_name} | 目标身份: {target_name}'
    )

    print('=' * 75)

    # ----------------------------------------
    # 10.1 检查 Gallery 和 Adv 文件夹
    # ----------------------------------------

    if not os.path.isdir(gallery_dir):

        print(f'[跳过] Gallery 不存在: {gallery_dir}')

        return None

    if not os.path.isdir(adv_dir):

        print(f'[跳过] Adv 文件夹不存在: {adv_dir}')

        return None

    # ----------------------------------------
    # 10.2 检查真实目标
    # ----------------------------------------

    target_path = os.path.abspath(
        os.path.join(
            gallery_dir,
            TARGET_FILENAME
        )
    )

    if not os.path.isfile(target_path):

        print(
            f'[跳过] 找不到真实目标: {target_path}'
        )

        return None

    # ----------------------------------------
    # 10.3 获取 Gallery 图像
    # ----------------------------------------

    gallery_paths = get_image_paths(
        gallery_dir
    )

    if not gallery_paths:

        print('[跳过] Gallery 为空')

        return None

    print(
        f'Gallery 原始图像数量: {len(gallery_paths)}'
    )

    # ----------------------------------------
    # 10.4 提取 Gallery 特征
    # ----------------------------------------

    gallery_paths, gallery_features, gallery_failed = extract_features(
        gallery_paths,
        model,
        desc=f'{model_name}-{target_name}-Gallery'
    )

    if gallery_features is None:

        print('[跳过] Gallery 特征提取失败')

        return None

    # 确认真实目标仍在 Gallery 中
    if target_path not in gallery_paths:

        print('[跳过] 真实目标特征提取失败')

        return None

    target_idx = gallery_paths.index(
        target_path
    )

    total_identities = len(
        gallery_paths
    )

    gallery_features = gallery_features.to(device)

    print(
        f'真实目标: {TARGET_FILENAME} (索引={target_idx})'
    )

    print(
        f'Gallery 有效身份数: {total_identities}'
    )

    print(
        f'Gallery 特征提取失败: {len(gallery_failed)}'
    )

    # ----------------------------------------
    # 10.5 获取对抗样本
    # ----------------------------------------

    adv_paths = get_image_paths(
        adv_dir
    )

    if not adv_paths:

        print('[跳过] 对抗样本文件夹为空')

        return None

    print(
        f'对抗样本原始数量: {len(adv_paths)}'
    )

    # ----------------------------------------
    # 10.6 提取对抗样本特征
    # ----------------------------------------

    adv_paths, adv_features, adv_failed = extract_features(
        adv_paths,
        model,
        desc=f'{model_name}-{target_name}-Adv'
    )

    if adv_features is None:

        print('[跳过] 对抗样本特征提取失败')

        return None

    adv_features = adv_features.to(device)

    total_adv = len(adv_paths)

    # ----------------------------------------
    # 10.7 计算 Rank
    # ----------------------------------------

    rank1_correct = 0

    rank5_correct = 0

    adv_ranks = []

    print('\n开始计算 Rank-1 / Rank-5...')

    with torch.inference_mode():

        for start in tqdm(
            range(0, total_adv, BATCH_SIZE),
            desc=f'{model_name}-{target_name}-Rank'
        ):

            end = min(
                start + BATCH_SIZE,
                total_adv
            )

            batch_features = adv_features[
                start:end
            ]

            # 计算与 Gallery 所有身份的余弦相似度
            similarities = torch.mm(
                batch_features,
                gallery_features.t()
            )

            # 按相似度降序排列
            sorted_indices = torch.argsort(
                similarities,
                dim=1,
                descending=True
            )

            # 找到 000.png 的排名
            target_positions = torch.where(
                sorted_indices == target_idx
            )[1] + 1

            batch_ranks = target_positions.cpu().numpy()

            # --------------------------------
            # 统计每个对抗样本
            # --------------------------------

            for rank in batch_ranks:

                rank = int(rank)

                adv_ranks.append(rank)

                if rank == 1:

                    rank1_correct += 1

                if rank <= 5:

                    rank5_correct += 1

    # ----------------------------------------
    # 10.8 计算最终指标
    # ----------------------------------------

    final_r1 = (
        rank1_correct / total_adv
    )

    final_r5 = (
        rank5_correct / total_adv
    )

    mean_rank = float(
        np.mean(adv_ranks)
    )

    min_rank = int(
        np.min(adv_ranks)
    )

    max_rank = int(
        np.max(adv_ranks)
    )

    # ----------------------------------------
    # 10.9 输出单组实验结果
    # ----------------------------------------

    print(
        f'\n========== {model_name} / {target_name} 最终结果 =========='
    )

    print(
        f'有效对抗样本数: {total_adv}'
    )

    print(
        f'对抗样本特征提取失败: {len(adv_failed)}'
    )

    print(
        f'目标库总身份数: {total_identities}'
    )

    print(
        f'Rank-1准确率: {final_r1:.4f} '
        f'({rank1_correct}/{total_adv})'
    )

    print(
        f'Rank-5准确率: {final_r5:.4f} '
        f'({rank5_correct}/{total_adv})'
    )

    print(
        f'平均排名: {mean_rank:.2f}'
    )

    print(
        f'最小排名: {min_rank}'
    )

    print(
        f'最大排名: {max_rank}'
    )

    # ----------------------------------------
    # 10.10 返回统计结果
    # ----------------------------------------

    return {

        'Model': model_name,

        'Target': target_name,

        'Gallery_Size': total_identities,

        'Adv_Total': len(
            get_image_paths(adv_dir)
        ),

        'Adv_Valid': total_adv,

        'Adv_Failed': len(adv_failed),

        'Rank1_Count': rank1_correct,

        'Rank5_Count': rank5_correct,

        'Rank1': final_r1,

        'Rank5': final_r5,

        'Mean_Rank': mean_rank,

        'Min_Rank': min_rank,

        'Max_Rank': max_rank

    }


# ============================================================
# 11. 打印全部 16 组实验结果
# ============================================================

def print_final_results(results):

    print('\n\n')

    print('=' * 115)

    print(
        '                 4 模型 × 4 目标身份 Rank 实验最终汇总'
    )

    print('=' * 115)

    print(
        f'{"Model":<15}'
        f'{"Target":<13}'
        f'{"Gallery":<11}'
        f'{"Adv":<9}'
        f'{"Failed":<9}'
        f'{"Rank-1":<13}'
        f'{"Rank-5":<13}'
        f'{"Mean Rank":<12}'
    )

    print('-' * 115)

    for model_name in MODEL_NAMES:

        for target_name in TARGET_NAMES:

            item = next(
                (
                    x for x in results
                    if x['Model'] == model_name
                    and x['Target'] == target_name
                ),
                None
            )

            if item is None:

                print(
                    f'{model_name:<15}'
                    f'{target_name:<13}'
                    f'{"-":<11}'
                    f'{"-":<9}'
                    f'{"-":<9}'
                    f'{"SKIPPED":<13}'
                    f'{"SKIPPED":<13}'
                    f'{"-":<12}'
                )

                continue

            print(
                f'{item["Model"]:<15}'
                f'{item["Target"]:<13}'
                f'{item["Gallery_Size"]:<11}'
                f'{item["Adv_Valid"]:<9}'
                f'{item["Adv_Failed"]:<9}'
                f'{item["Rank1"]:<13.4f}'
                f'{item["Rank5"]:<13.4f}'
                f'{item["Mean_Rank"]:<12.2f}'
            )

    print('=' * 115)

    print(
        f'\n成功完成实验: {len(results)}/16 组'
    )

    print(
        f'未完成实验: {16 - len(results)}/16 组'
    )


# ============================================================
# 12. 主程序：4 模型 × 4 身份
# ============================================================

def main():

    setup_seed(42)

    results = []

    total_combinations = 16

    completed = 0

    # ----------------------------------------
    # 检查路径配置
    # ----------------------------------------

    print('\n========== 检查路径配置 ==========')

    for target_name in TARGET_NAMES:

        print(
            f'{target_name} Gallery: '
            f'{GALLERY_DIRS[target_name]}'
        )

    for model_name in MODEL_NAMES:

        for target_name in TARGET_NAMES:

            print(
                f'{model_name}/{target_name}: '
                f'{ADV_DIRS[model_name][target_name]}'
            )

    # ----------------------------------------
    # 开始实验
    # ----------------------------------------

    print('\n' + '=' * 85)

    print(
        '开始执行 4 模型 × 4 目标身份，共 16 组 Rank 实验'
    )

    print('=' * 85)

    # 外层遍历模型：每个模型只加载一次
    for model_name in MODEL_NAMES:

        print('\n\n' + '#' * 85)

        print(
            f'当前评估模型: {model_name}'
        )

        print('#' * 85)

        model = None

        try:

            # 加载当前模型
            model = get_fr_model(
                model_name
            )

            # 内层遍历四个目标身份
            for target_name in TARGET_NAMES:

                completed += 1

                print(
                    f'\n实验进度: {completed}/{total_combinations}'
                )

                try:

                    result = evaluate_one_identity(

                        model_name=model_name,

                        target_name=target_name,

                        gallery_dir=GALLERY_DIRS[target_name],

                        adv_dir=ADV_DIRS[model_name][target_name],

                        model=model

                    )

                    if result is not None:

                        results.append(result)

                except Exception as e:

                    print(
                        f'\n[实验错误] '
                        f'{model_name}/{target_name}: {e}'
                    )

        except Exception as e:

            print(
                f'\n[模型加载失败] {model_name}: {e}'
            )

        finally:

            # 释放模型显存
            if model is not None:

                del model

            gc.collect()

            if torch.cuda.is_available():

                torch.cuda.empty_cache()

            print(
                f'\n{model_name} 模型资源已释放'
            )

    # ----------------------------------------
    # 最终打印 16 组实验结果
    # ----------------------------------------

    print_final_results(results)

    print('\n全部实验执行结束！')


# ============================================================
# Main
# ============================================================

if __name__ == '__main__':

    main()
