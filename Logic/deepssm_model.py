import torch
from torch import nn
from collections import OrderedDict


class ConvolutionalBackbone(nn.Module):
    """
    DeepSSM 卷积特征提取器。
    使用与ShapeWorks训练阶段一致的网络结构，固定 Flatten 后的特征维度为 5760。
    """

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            OrderedDict(
                [
                    ("conv1", nn.Conv3d(1, 12, kernel_size=5)),
                    ("bn1", nn.BatchNorm3d(12)),
                    ("relu1", nn.PReLU()),
                    ("mp1", nn.MaxPool3d(kernel_size=2)),
                    ("conv2", nn.Conv3d(12, 24, kernel_size=5)),
                    ("bn2", nn.BatchNorm3d(24)),
                    ("relu2", nn.PReLU()),
                    ("conv3", nn.Conv3d(24, 48, kernel_size=5)),
                    ("bn3", nn.BatchNorm3d(48)),
                    ("relu3", nn.PReLU()),
                    ("mp2", nn.MaxPool3d(kernel_size=2)),
                    ("conv4", nn.Conv3d(48, 96, kernel_size=5)),
                    ("bn4", nn.BatchNorm3d(96)),
                    ("relu4", nn.PReLU()),
                    ("conv5", nn.Conv3d(96, 192, kernel_size=5)),
                    ("bn5", nn.BatchNorm3d(192)),
                    ("relu5", nn.PReLU()),
                    ("mp3", nn.MaxPool3d(kernel_size=2)),
                    ("flatten", nn.Flatten()),
                    ("fc1", nn.Linear(5760, 384)),
                    ("relu6", nn.PReLU()),
                    ("fc2", nn.Linear(384, 96)),
                    ("relu7", nn.PReLU()),
                ]
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)


class DeterministicEncoder(nn.Module):
    """
    将卷积特征映射到 PCA 潜空间。
    """

    def __init__(self, latent_dim: int):
        super().__init__()
        self.ConvolutionalBackbone = ConvolutionalBackbone()
        self.pca_pred = nn.Sequential(OrderedDict([("linear", nn.Linear(96, latent_dim))]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.ConvolutionalBackbone(x)
        return self.pca_pred(features)


class DeterministicLinearDecoder(nn.Module):
    """
    将 PCA 分数映射回 3D 粒子点云。
    """

    def __init__(self, latent_dim: int, num_points: int):
        super().__init__()
        self.num_points = num_points
        self.fc_fine = nn.Linear(latent_dim, num_points * 3)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        corr = self.fc_fine(latent)
        return corr.view(-1, self.num_points, 3)


class DeepSSMNet(nn.Module):
    """
    与 ShapeWorks DeepSSM 训练阶段兼容的网络定义。
    """

    def __init__(self, latent_dim: int = 16, num_points: int = 1024):
        super().__init__()
        self.encoder = DeterministicEncoder(latent_dim)
        self.decoder = DeterministicLinearDecoder(latent_dim, num_points)

    def forward(self, x: torch.Tensor):
        latent = self.encoder(x)
        points = self.decoder(latent)
        return latent, points












