import os
import torch
import numpy as np
import random
from torchvision import transforms
from PIL import Image
from fr_model import IRSE_50
import torch.nn.functional as F
import torch.nn as nn
from fr_model import IRSE_50, MobileFaceNet, IR_152, InceptionResnetV1

device = torch.device('cuda')


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


import re


# 自然排序：确保按数字顺序而不是字符串顺序排序
def natural_sort_key(s):
    return [int(text) if text.isdigit() else text.lower() for text in re.split('([0-9]+)', s)]


# 获取模型
def get_fr_model(name):
    if name == 'IRSE50':
        model = IRSE_50()
        model.load_state_dict(torch.load('./irse50.pth', map_location=torch.device('cpu')))
    elif name == 'MobileFace':
        model = MobileFaceNet(512)
        model.load_state_dict(torch.load('./mobile_face.pth', map_location=torch.device('cpu')))
    elif name == 'IR152':
        model = IR_152([112, 112])
        model.load_state_dict(torch.load('./ir152.pth', map_location=torch.device('cpu')))
    elif name == 'FaceNet':
        model = InceptionResnetV1(num_classes=8631)
        model.load_state_dict(torch.load('./facenet.pth', map_location=torch.device('cpu')))
    else:
        raise ValueError(f'Invalid model name: {name}')

    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    return model.cuda()


# 保存余弦相似度分数到txt
def save_cos_sim_scores_txt(cos_sim_scores_dict, filename):
    with open(filename, 'w') as f:
        for model_name, scores in cos_sim_scores_dict.items():
            f.write(f"{model_name}:\n")
            for score in scores:
                f.write(f"{score.item()}\n")
            f.write("\n")
    print(f"Cosine similarity scores saved to {filename}")


# 攻击成功率计算（修复阈值读取BUG）
def asr_calculation(cos_sim_scores_dict, model_name):
    """
    计算攻击成功率
    :param cos_sim_scores_dict: 余弦相似度字典
    :param model_name: 指定模型名（用于读取对应阈值）
    """
    total_values = []
    for key, values in cos_sim_scores_dict.items():
        total_values.extend(values)

    # 修复：基于传入的model_name读取阈值，而非循环内的key
    th01, th001, th0001 = th_dict[model_name]
    total = len(total_values)
    if total == 0:
        print("Warning: No similarity scores to calculate ASR!")
        return

    success01 = sum(1 for v in total_values if v > th01)
    success001 = sum(1 for v in total_values if v > th001)
    success0001 = sum(1 for v in total_values if v > th0001)

    print(f"Total attack success(far@0.1) rate: {success01 / total:.6f}")
    print(f"Total attack success(far@0.01) rate: {success001 / total:.6f}")
    print(f"Total attack success(far@0.001) rate: {success0001 / total:.6f}")


# 模型对应的阈值
th_dict = {
    'IR152': (0.094632, 0.166788, 0.227922),
    'IRSE50': (0.144840, 0.241045, 0.312703),
    'FaceNet': (0.256587, 0.409131, 0.591191),
    'MobileFace': (0.183635, 0.301611, 0.380878)
}


# 图像处理函数（复用，无需修改）
def process_image_and_calculate_asr(image1_path, image2_path, model_name, cos_sim_scores_dict,
                                    model=None, transform=None, target_feature=None):
    """
    处理单对图像并计算余弦相似度
    :param image1_path: 源图像路径
    :param image2_path: 目标图像路径（单张）
    :param model_name: 使用的模型名称
    :param cos_sim_scores_dict: 存储相似度的字典
    """
    # 目录调用时复用模型；仍支持原来的四参数调用
    if model is None:
        model = get_fr_model(model_name)
    # 适配不同模型的输入尺寸
    target_size = (160, 160) if model_name == 'FaceNet' else (112, 112)

    # 图像转换
    if transform is None:
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

    # 读取并处理图像
    try:
        img1 = Image.open(image1_path).convert('RGB')  # 确保RGB格式
        if target_feature is None:
            img2 = Image.open(image2_path).convert('RGB')
    except Exception as e:
        print(f"Error reading images {image1_path} / {image2_path}: {e}")
        return

    img1 = transform(img1).unsqueeze(0).cuda()
    if target_feature is None:
        img2 = transform(img2).unsqueeze(0).cuda()

    # 提取特征向量
    with torch.no_grad():
        feature1 = model(F.interpolate(img1, target_size, mode='bilinear', align_corners=True))
        if target_feature is None:
            feature2 = model(F.interpolate(img2, target_size, mode='bilinear', align_corners=True))
        else:
            feature2 = target_feature

    # 计算余弦相似度
    cos_sim = F.cosine_similarity(feature1, feature2)
    # 搬到 CPU 保存，数值精度不变，后续阈值统计无需逐项同步 GPU
    cos_sim = cos_sim.detach().cpu()
    cos_sim_scores_dict[model_name].append(cos_sim)
    print(f"Cosine similarity: {cos_sim.item():.6f}")


# 处理数据集并计算 ASR（核心修改：目标为单张图像）
def process_dataset_and_calculate_asr(source_image_dir, target_image_path, model_name):
    """
    处理源文件夹中的所有图像，与单张目标图像计算相似度并统计ASR
    :param source_image_dir: 源图像文件夹路径
    :param target_image_path: 目标图像单文件路径（非文件夹）
    :param model_name: 使用的模型名称
    """
    # 校验目标文件是否存在
    if not os.path.exists(target_image_path):
        raise FileNotFoundError(f"Target image not found: {target_image_path}")

    # 读取并排序源图像列表
    source_images = [f for f in os.listdir(source_image_dir)
                     if f.endswith(('.jpg', '.png', '.jpeg'))]
    if not source_images:
        raise ValueError(f"No images found in source directory: {source_image_dir}")

    # 自然排序源图像
    source_images = sorted(source_images, key=natural_sort_key)

    # 初始化相似度字典
    cos_sim_scores_dict = {model_name: []}

    # 加速：整个目录只加载一次模型，固定目标图也只提取一次特征
    model = get_fr_model(model_name)
    target_size = (160, 160) if model_name == 'FaceNet' else (112, 112)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    try:
        with Image.open(target_image_path) as original:
            target_image = original.convert('RGB')
        target_image = transform(target_image).unsqueeze(0).cuda()
    except Exception as e:
        print(f"Error reading target image {target_image_path}: {e}")
        return
    with torch.no_grad():
        target_feature = model(F.interpolate(target_image, target_size,
                                            mode='bilinear', align_corners=True))
    del target_image

    # 遍历所有源图像，与同一目标图像计算相似度
    for source_img in source_images:
        source_image_path = os.path.join(source_image_dir, source_img)
        print(f"\nProcessing {source_image_path} vs {target_image_path}")
        process_image_and_calculate_asr(source_image_path, target_image_path,
                                        model_name, cos_sim_scores_dict,
                                        model=model, transform=transform,
                                        target_feature=target_feature)

    # 计算并打印总的 ASR（传入model_name用于读取阈值）
    asr_calculation(cos_sim_scores_dict, model_name)

    # 保存相似度分数到 txt 文件
    save_path = f"./txt"
    # 确保保存目录存在
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    save_cos_sim_scores_txt(cos_sim_scores_dict, save_path)


# 示例使用：目标为单张图像
if __name__ == "__main__":
    # 配置路径（修改为你的实际路径）
    source_image_dir = './source'  # 源图像文件夹
    target_image_path = '.jpg'  # 单张目标图像（替换为你的实际文件名）
    model_name = 'IRSE50'  # 设定要使用的模型名称

    # 执行计算
    process_dataset_and_calculate_asr(source_image_dir, target_image_path, model_name)
