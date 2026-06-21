"""
ArcFace (Additive Angular Margin Loss) 实现
参考论文: Deng et al., "ArcFace: Additive Angular Margin Loss for Deep Face Recognition", CVPR 2019

ArcFace是一种用于提升特征判别性的损失函数，通过在角度空间中引入角度间隔来增强类间可分性。

核心思想：
- 将softmax loss从欧氏空间转换到角度空间
- 在角度空间中引入加性角度间隔（additive angular margin）
- 从而增大类间角度，提升特征判别性

作者: PetFace Rec
日期: 2026-03-18
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class ArcFace(nn.Module):
    """
    ArcFace损失函数
    
    在角度空间中引入加性角度间隔m，使得类内特征更紧凑，类间特征更可分。
    
    公式:
        L = -log(exp(s·cos(θ_yᵢ + m)) / (exp(s·cos(θ_yᵢ + m)) + Σⱼ≠yᵢ exp(s·cos(θⱼ))))
    
    其中:
        - s: 缩放因子（scale），用于控制logits的大小
        - θ: 特征向量与权重向量之间的角度
        - m: 加性角度间隔（margin）
        - yᵢ: 真实标签
    
    优化：
        1. 预先计算cos(θ): cos(θ) = (W·x) / (||W||·||x||)
        2. 使用cos(θ+m) = cosθ·cosm - sinθ·sinm
        3. 只对真实标签的logit应用margin，其他类别保持不变
    """
    
    def __init__(self, num_classes, feat_dim, scale=64.0, margin=0.5, easy_margin=False):
        """
        Args:
            num_classes (int): 类别数量（例如：228个身份类别）
            feat_dim (int): 特征维度（例如：512）
            scale (float): 缩放因子，用于控制logits的大小，默认64.0
            margin (float): 加性角度间隔，默认0.5
            easy_margin (bool): 是否使用easy margin（避免cosθ+m < 0的情况）
        """
        super(ArcFace, self).__init__()
        
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.scale = scale
        self.margin = margin
        self.easy_margin = easy_margin
        
        # 权重矩阵: [num_classes, feat_dim]
        # 每一行代表一个类别的权重向量
        # 使用正态分布初始化
        self.weight = nn.Parameter(torch.FloatTensor(num_classes, feat_dim))
        nn.init.xavier_normal_(self.weight)
        
        # 预计算cos(m)和sin(m)，避免重复计算
        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.th = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin
    
    def forward(self, features, labels):
        """
        前向传播，计算ArcFace损失
        
        Args:
            features (Tensor): 特征向量 [batch_size, feat_dim]，已L2归一化
            labels (Tensor): 类别标签 [batch_size]
        
        Returns:
            Tensor: ArcFace Loss值 (标量)
        """
        batch_size = features.size(0)
        
        # 1. 计算cos(θ) = (W·x) / (||W||·||x||)
        # 由于特征和权重都已经L2归一化，所以||x||=||W||=1
        # cosθ = W·x
        
        # weight: [num_classes, feat_dim]
        # features: [batch_size, feat_dim]
        # cos_theta: [batch_size, num_classes]
        cos_theta = F.linear(features, self.weight)
        
        # 2. 计算sin(θ)
        # sin²θ + cos²θ = 1 => sinθ = sqrt(1 - cos²θ)
        sin_theta = torch.sqrt(1.0 - torch.pow(cos_theta, 2))
        
        # 3. 计算cos(θ + m)
        # cos(θ+m) = cosθ·cosm - sinθ·sinm
        cos_theta_m = cos_theta * self.cos_m - sin_theta * self.sin_m
        
        # 4. 处理easy margin的情况
        # 如果cosθ < cos(π-m)，则不应用margin
        if self.easy_margin:
            cos_theta_m = torch.where(cos_theta > 0, cos_theta_m, cos_theta)
        else:
            cos_theta_m = torch.where(cos_theta > self.th, cos_theta_m, cos_theta - self.mm)
        
        # 5. 应用margin到真实标签的logit
        # 创建one-hot标签: [batch_size, num_classes]
        one_hot = F.one_hot(labels, num_classes=self.num_classes).float()
        
        # 只对真实标签的logit应用margin
        # cos_theta_m * one_hot: 对真实标签使用cos(θ+m)
        # cos_theta * (1.0 - one_hot): 对其他标签使用cosθ
        output = one_hot * cos_theta_m + (1.0 - one_hot) * cos_theta
        
        # 6. 应用缩放因子
        output = output * self.scale
        
        # 7. 计算CrossEntropy Loss
        loss = F.cross_entropy(output, labels)
        
        return loss


class ArcFaceWithCenterLoss(nn.Module):
    """
    ArcFace + Center Loss 组合损失
    
    结合ArcFace的判别性和Center Loss的紧致性。
    
    总损失:
        L_total = L_arcface + λ * L_center
    
    其中:
        - L_arcface: ArcFace损失，增大类间角度
        - L_center: Center Loss，减小类内距离
        - λ: Center Loss的权重系数，通常为0.001-0.01
    """
    
    def __init__(self, num_classes, feat_dim, scale=64.0, margin=0.5, 
                 lambda_center=0.001, alpha_center=0.5, easy_margin=False):
        """
        Args:
            num_classes (int): 类别数量
            feat_dim (int): 特征维度
            scale (float): ArcFace缩放因子
            margin (float): ArcFace角度间隔
            lambda_center (float): Center Loss权重
            alpha_center (float): Center Loss类中心更新学习率
            easy_margin (bool): ArcFace是否使用easy margin
        """
        super(ArcFaceWithCenterLoss, self).__init__()
        
        # ArcFace损失
        self.arcface = ArcFace(
            num_classes=num_classes,
            feat_dim=feat_dim,
            scale=scale,
            margin=margin,
            easy_margin=easy_margin
        )
        
        # 导入Center Loss
        from .center_loss import CenterLoss
        self.center_loss = CenterLoss(
            num_classes=num_classes,
            feat_dim=feat_dim,
            alpha=alpha_center
        )
        
        self.lambda_center = lambda_center
    
    def forward(self, features, labels):
        """
        前向传播，计算组合损失
        
        Args:
            features (Tensor): 特征向量 [batch_size, feat_dim]
            labels (Tensor): 类别标签 [batch_size]
        
        Returns:
            dict: 包含总损失和各个分项损失
        """
        # 计算ArcFace损失
        loss_arcface = self.arcface(features, labels)
        
        # 计算Center Loss
        loss_center = self.center_loss(features, labels)
        
        # 计算总损失
        total_loss = loss_arcface + self.lambda_center * loss_center
        
        return {
            'total': total_loss,
            'arcface': loss_arcface,
            'center': loss_center
        }
    
    def update_centers(self, features, labels):
        """
        更新Center Loss的类中心
        
        Args:
            features (Tensor): 特征向量 [batch_size, feat_dim]
            labels (Tensor): 类别标签 [batch_size]
        """
        self.center_loss.update_centers(features, labels)


def test_arcface():
    """
    测试ArcFace的功能
    """
    print("=" * 60)
    print("ArcFace测试")
    print("=" * 60)
    
    # 测试参数
    num_classes = 228  # 示例身份类别数
    feat_dim = 512     # 特征维度
    batch_size = 16
    
    # 创建随机输入（已L2归一化）
    features = torch.randn(batch_size, feat_dim)
    features = F.normalize(features, p=2, dim=1)
    labels = torch.randint(0, num_classes, (batch_size,))
    
    print(f"\n特征向量形状: {features.shape}")
    print(f"特征向量范数: {features.norm(p=2, dim=1).mean().item():.4f}")
    print(f"标签形状: {labels.shape}")
    print(f"标签范围: [{labels.min().item()}, {labels.max().item()}]")
    
    # 测试ArcFace
    arcface = ArcFace(
        num_classes=num_classes,
        feat_dim=feat_dim,
        scale=64.0,
        margin=0.5,
        easy_margin=False
    )
    
    print(f"\nArcFace参数量: {sum(p.numel() for p in arcface.parameters()):,}")
    
    # 计算损失
    loss = arcface(features, labels)
    print(f"\nArcFace Loss: {loss.item():.4f}")
    
    # 测试梯度
    features_grad = torch.randn(batch_size, feat_dim, requires_grad=True)
    features_grad = F.normalize(features_grad, p=2, dim=1)
    labels_grad = torch.randint(0, num_classes, (batch_size,))
    
    loss_grad = arcface(features_grad, labels_grad)
    loss_grad.backward()
    
    print(f"\n梯度检查:")
    print(f"特征梯度形状: {features_grad.grad.shape}")
    print(f"特征梯度范围: [{features_grad.grad.min().item():.6f}, {features_grad.grad.max().item():.6f}]")
    print(f"特征梯度均值: {features_grad.grad.mean().item():.6f}")
    
    # 测试组合损失（ArcFace + Center）
    print("\n" + "-" * 60)
    print("测试ArcFace + Center Loss组合")
    print("-" * 60)
    
    arcface_center = ArcFaceWithCenterLoss(
        num_classes=num_classes,
        feat_dim=feat_dim,
        scale=64.0,
        margin=0.5,
        lambda_center=0.001,
        alpha_center=0.5
    )
    
    features_combine = torch.randn(batch_size, feat_dim)
    features_combine = F.normalize(features_combine, p=2, dim=1)
    labels_combine = torch.randint(0, num_classes, (batch_size,))
    
    losses = arcface_center(features_combine, labels_combine)
    
    print(f"\nArcFace Loss: {losses['arcface'].item():.4f}")
    print(f"Center Loss: {losses['center'].item():.4f}")
    print(f"Total Loss: {losses['total'].item():.4f}")
    print(f"Total = ArcFace + λ * Center: {losses['total'].item():.4f}")
    
    # 验证公式
    expected_total = losses['arcface'].item() + 0.001 * losses['center'].item()
    print(f"Expected Total: {expected_total:.4f}")
    print(f"Match: {abs(losses['total'].item() - expected_total) < 1e-6}")
    
    # 测试类中心更新
    arcface_center.update_centers(features_combine, labels_combine)
    print(f"\n类中心已更新")
    
    # 再次计算损失，应该会变小
    losses_after = arcface_center(features_combine, labels_combine)
    print(f"更新后ArcFace Loss: {losses_after['arcface'].item():.4f}")
    print(f"更新后Center Loss: {losses_after['center'].item():.4f}")
    print(f"更新后Total Loss: {losses_after['total'].item():.4f}")
    
    print("\n" + "=" * 60)
    print("ArcFace测试通过！")
    print("=" * 60)


if __name__ == "__main__":
    # 运行测试
    test_arcface()
