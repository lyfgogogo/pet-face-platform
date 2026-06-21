"""
Center Loss: A Discriminative Feature Learning Approach for Deep Face Recognition
论文：Center Loss for Discriminative Feature Learning
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CenterLoss(nn.Module):
    """
    Center Loss: 最小化类内距离
    
    Args:
        num_classes: 类别数
        feat_dim: 特征维度
        alpha: 中心更新的学习率
    """
    def __init__(self, num_classes, feat_dim, alpha=0.5):
        super(CenterLoss, self).__init__()
        
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.alpha = alpha
        
        # 可学习的中心点
        self.centers = nn.Parameter(torch.randn(num_classes, feat_dim))
    
    def forward(self, features, labels):
        """
        Args:
            features: (B, feat_dim) 特征向量
            labels: (B,) 类别标签
        """
        batch_size = features.size(0)
        
        # 获取每个样本对应的中心点
        centers_batch = self.centers[labels]  # (B, feat_dim)
        
        # 计算距离
        loss = F.mse_loss(features, centers_batch)
        
        return loss
    
    @torch.no_grad()
    def update_centers(self, features, labels):
        """
        更新中心点（在训练后调用）
        """
        batch_size = features.size(0)
        
        for i in range(self.num_classes):
            # 找到属于类别i的所有样本
            mask = (labels == i)
            if mask.sum() > 0:
                # 计算类别i的均值
                mean_features = features[mask].mean(dim=0)
                # 更新中心点
                self.centers[i] = self.centers[i] + self.alpha * (mean_features - self.centers[i])
