"""
CBAM版本训练配置 - 支持Center Loss、Mixup、CutMix
"""

import os
import platform
from configs.config import Config


class ConfigCBAM(Config):
    """CBAM版本配置"""

    # ─── 路径配置 ──────────────────────────────────────────
    # 继承自Config

    # ─── 数据配置 ──────────────────────────────────────────
    # 继承自Config

    # ─── 模型配置 ──────────────────────────────────────────
    # 继承自Config

    # ─── 训练配置 ──────────────────────────────────────────
    batch_size = 64  # 增大batch size以适应Mixup/CutMix
    epochs = 150     # 增加训练轮数
    lr = 0.1         # 更高的初始学习率
    milestones = [60, 100, 130]  # 学习率衰减节点
    gamma = 0.1
    weight_decay = 5e-4
    momentum = 0.9

    # 学习率调度器类型
    scheduler = 'multistep'  # 'multistep' 或 'cosine'

    # ─── ArcFace 超参数 ──────────────────────────────────────
    arcface_margin = 0.5
    arcface_scale = 64

    # ─── Center Loss 超参数 ──────────────────────────────────
    center_alpha = 0.5        # 中心点更新学习率
    center_lambda = 0.001     # Center Loss权重

    # ─── 数据增强配置 ──────────────────────────────────────
    use_mixup = True          # 是否使用Mixup
    mixup_alpha = 0.4         # Mixup的Beta分布参数

    use_cutmix = False        # 是否使用CutMix（CutMix通常用于检测任务，这里作为可选）
    cutmix_alpha = 1.0        # CutMix的Beta分布参数

    # ─── 基础数据增强 ──────────────────────────────────────
    # 继承自Config

    # ─── 早停配置 ────────────────────────────────────────────
    early_stopping_patience = 20  # 早停耐心值

    # ─── 日志配置 ────────────────────────────────────────────
    log_interval = 50        # 打印间隔
    save_interval = 10        # 保存checkpoint间隔

    # ─── 随机种子 ────────────────────────────────────────────
    seed = 42

    # ─── 属性 ────────────────────────────────────────────────
    @property
    def train_dir(self):
        """训练集路径"""
        return os.path.join(self.DATA_DIR, 'train')

    @property
    def val_dir(self):
        """验证集路径"""
        return os.path.join(self.DATA_DIR, 'val')

    @property
    def train_transform(self):
        """训练数据增强"""
        from torchvision import transforms

        return transforms.Compose([
            transforms.Resize((self.IMG_SIZE, self.IMG_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(self.AUGMENT_ROTATION),
            transforms.ColorJitter(
                brightness=self.AUGMENT_BRIGHTNESS,
                contrast=self.AUGMENT_CONTRAST,
                saturation=self.AUGMENT_CONTRAST,
                hue=0.05
            ),
            transforms.RandomGrayscale(p=self.AUGMENT_GRAYSCALE),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    @property
    def val_transform(self):
        """验证数据变换"""
        from torchvision import transforms

        return transforms.Compose([
            transforms.Resize((self.IMG_SIZE, self.IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
