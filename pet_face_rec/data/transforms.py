"""
数据变换和增强模块

提供图像预处理和数据增强功能。

作者: PetFace Rec
日期: 2026-03-18
"""

import torch
import torchvision.transforms as transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
from PIL import Image


def get_train_transforms(img_size=112):
    """
    获取训练时的数据变换
    
    Args:
        img_size (int): 图像大小
    
    Returns:
        transform: 数据变换对象
    """
    return A.Compose([
        # 随机水平翻转
        A.HorizontalFlip(p=0.5),
        
        # 随机旋转
        A.Rotate(limit=15, p=0.5),
        
        # 随机缩放
        A.RandomScale(scale_limit=0.1, p=0.5),
        
        # 颜色抖动
        A.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.1,
            p=0.5
        ),
        
        # 随机模糊
        A.OneOf([
            A.MotionBlur(blur_limit=3, p=1.0),
            A.MedianBlur(blur_limit=3, p=1.0),
            A.GaussianBlur(blur_limit=3, p=1.0),
        ], p=0.3),
        
        # 随机噪声
        A.OneOf([
            A.GaussNoise(p=1.0),
            A.ISONoise(p=1.0),
        ], p=0.3),
        
        # 调整大小
        A.Resize(img_size, img_size),
        
        # 归一化
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
        
        # 转换为Tensor
        ToTensorV2(),
    ])


def get_val_transforms(img_size=112):
    """
    获取验证/测试时的数据变换
    
    Args:
        img_size (int): 图像大小
    
    Returns:
        transform: 数据变换对象
    """
    return A.Compose([
        # 调整大小
        A.Resize(img_size, img_size),
        
        # 归一化
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
        
        # 转换为Tensor
        ToTensorV2(),
    ])


def get_detection_train_transforms(img_size=640):
    """
    获取检测任务训练时的数据变换
    
    Args:
        img_size (int): 图像大小
    
    Returns:
        transform: 数据变换对象
    """
    return A.Compose([
        # 随机水平翻转
        A.HorizontalFlip(p=0.5),
        
        # 随机缩放
        A.RandomScale(scale_limit=0.2, p=0.5),
        
        # 随机裁剪
        A.RandomCrop(height=img_size, width=img_size, p=0.5),
        
        # 调整大小
        A.Resize(img_size, img_size),
        
        # 归一化
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
        
        # 转换为Tensor
        ToTensorV2(),
    ], bbox_params=A.BboxParams(
        format='coco',
        min_visibility=0.3,
        label_fields=['category_ids']
    ))


def get_detection_val_transforms(img_size=640):
    """
    获取检测任务验证/测试时的数据变换
    
    Args:
        img_size (int): 图像大小
    
    Returns:
        transform: 数据变换对象
    """
    return A.Compose([
        # 调整大小
        A.Resize(img_size, img_size),
        
        # 归一化
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
        
        # 转换为Tensor
        ToTensorV2(),
    ], bbox_params=A.BboxParams(
        format='coco',
        label_fields=['category_ids']
    ))


def denormalize(tensor, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
    """
    反归一化图像
    
    Args:
        tensor (Tensor): 归一化后的图像 [C, H, W]
        mean (list): 均值
        std (list): 标准差
    
    Returns:
        Tensor: 反归一化后的图像 [C, H, W]
    """
    mean = torch.tensor(mean).view(3, 1, 1)
    std = torch.tensor(std).view(3, 1, 1)
    
    return tensor * std + mean


def tensor_to_pil(tensor):
    """
    将Tensor转换为PIL图像
    
    Args:
        tensor (Tensor): 图像Tensor [C, H, W], 范围[0, 1]
    
    Returns:
        PIL.Image: PIL图像
    """
    # 转换为numpy数组
    img = tensor.mul(255).permute(1, 2, 0).byte().numpy()
    
    # 转换为PIL图像
    return Image.fromarray(img)


def test_transforms():
    """
    测试数据变换
    """
    print("=" * 60)
    print("数据变换测试")
    print("=" * 60)
    
    # 创建随机图像
    img = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    
    print(f"\n原始图像形状: {img.shape}")
    print(f"原始图像数据类型: {img.dtype}")
    print(f"原始图像范围: [{img.min()}, {img.max()}]")
    
    # 测试训练变换
    print("\n" + "-" * 60)
    print("测试训练变换")
    print("-" * 60)
    
    train_transform = get_train_transforms(img_size=112)
    transformed = train_transform(image=img)
    img_tensor = transformed['image']
    
    print(f"\n变换后图像形状: {img_tensor.shape}")
    print(f"变换后图像数据类型: {img_tensor.dtype}")
    print(f"变换后图像范围: [{img_tensor.min():.4f}, {img_tensor.max():.4f}]")
    print(f"变换后图像均值: {img_tensor.mean():.4f}")
    print(f"变换后图像标准差: {img_tensor.std():.4f}")
    
    # 测试验证变换
    print("\n" + "-" * 60)
    print("测试验证变换")
    print("-" * 60)
    
    val_transform = get_val_transforms(img_size=112)
    val_transformed = val_transform(image=img)
    val_img_tensor = val_transformed['image']
    
    print(f"\n验证变换后图像形状: {val_img_tensor.shape}")
    print(f"验证变换后图像范围: [{val_img_tensor.min():.4f}, {val_img_tensor.max():.4f}]")
    
    # 测试反归一化
    print("\n" + "-" * 60)
    print("测试反归一化")
    print("-" * 60)
    
    denorm_img = denormalize(val_img_tensor)
    print(f"\n反归一化后图像范围: [{denorm_img.min():.4f}, {denorm_img.max():.4f}]")
    
    # 测试转换为PIL
    print("\n" + "-" * 60)
    print("测试转换为PIL图像")
    print("-" * 60)
    
    # 先裁剪到[0, 1]
    clipped_img = torch.clamp(denorm_img, 0, 1)
    pil_img = tensor_to_pil(clipped_img)
    
    print(f"\nPIL图像大小: {pil_img.size}")
    print(f"PIL图像模式: {pil_img.mode}")
    
    # 测试检测变换
    print("\n" + "-" * 60)
    print("测试检测变换")
    print("-" * 60)
    
    detection_transform = get_detection_train_transforms(img_size=640)
    bboxes = [[10, 10, 100, 100], [200, 200, 300, 300]]  # COCO格式 [x, y, w, h]
    category_ids = [0, 1]
    
    detection_transformed = detection_transform(
        image=img,
        bboxes=bboxes,
        category_ids=category_ids
    )
    
    print(f"\n检测变换后图像形状: {detection_transformed['image'].shape}")
    print(f"检测变换后边界框数量: {len(detection_transformed['bboxes'])}")
    print(f"边界框: {detection_transformed['bboxes']}")
    print(f"类别ID: {detection_transformed['category_ids']}")
    
    print("\n" + "=" * 60)
    print("数据变换测试通过！")
    print("=" * 60)


if __name__ == "__main__":
    # 运行测试
    test_transforms()
