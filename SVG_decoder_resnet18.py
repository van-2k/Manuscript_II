import torch
import torch.nn as nn
import torchvision.models as models
import torch.nn.functional as F

class ColorSpatialAttention(nn.Module):
    def __init__(self, in_channels):
        super(ColorSpatialAttention, self).__init__()
        # 通道注意力
        self.channel_fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // 8, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_channels // 8, in_channels, 1, bias=False),
            nn.Sigmoid()
        )
        # 空间注意力
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )

    def forward(self, x):
        # 通道注意力
        ca = self.channel_fc(x)
        x = x * ca

        # 空间注意力
        max_pool = torch.max(x, dim=1, keepdim=True)[0]
        avg_pool = torch.mean(x, dim=1, keepdim=True)
        sa = self.spatial_conv(torch.cat([avg_pool, max_pool], dim=1))
        x = x * sa
        return x


class WatermarkDecoder(nn.Module):
    def __init__(self):
        super(WatermarkDecoder, self).__init__()

        # 使用 ResNet18 作为特征提取器
        resnet = models.resnet18(pretrained=True)
        self.feature_extractor = nn.Sequential(*list(resnet.children())[:-2])  # 去掉最后的全连接层和平均池化层

        self.attention = ColorSpatialAttention(in_channels=512)  # ResNet18 输出通道是 512

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))  # 全局平均池化
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 128),  # ResNet18 输出是 512 通道
            nn.ReLU(),
            nn.Linear(128, 8),  # 输出 4 位二进制信息
        )

    def forward(self, image):
        features = self.feature_extractor(image)  # shape: [B, 512, H/32, W/32]
        attended = self.attention(features)       # shape: [B, 512, H/32, W/32]
        pooled = self.global_pool(attended)       # shape: [B, 512, 1, 1]
        out = self.fc(pooled)                     # shape: [B, 4]
        return out

if __name__ == "__main__":
    # 输入图像 (B, 3, 320, 320)
    dummy_image = torch.rand(1, 3, 320, 320)  # 单张图像，batch_size=1

    # 初始化模型
    model = WatermarkDecoder()

    # 前向推理，得到输出水印信息
    output_info = model(dummy_image)

    print("Encoded watermark information:\n", output_info)
