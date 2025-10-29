import torch
import torch.nn as nn
import torch.nn.functional as F

# class ColorWatermarkEncoder(nn.Module):
#     def __init__(self, in_channels=3, wm_bits=4, num_points=20, img_size=256, max_pixel_offset=0.02):
#         """
#         Args:
#             in_channels: 输入图像通道数 (默认 3)
#             wm_bits: 水印比特数 (默认 8)
#             num_points: 坐标点数量 (默认 80)
#             img_size: 输入图像边长 (默认 256)
#             max_pixel_offset: 最大像素级扰动 (默认 0.02，归一化范围)
#         """
#         super(ColorWatermarkEncoder, self).__init__()
#
#         # 图像特征提取（自适应池化到 1x1，尺寸无关，适配 256x256）
#         self.encoder = nn.Sequential(
#             nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False),
#             nn.BatchNorm2d(64),
#             nn.ReLU(inplace=False),  # 使用默认 ReLU 函数
#
#             nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),  # 256 -> 128
#             nn.BatchNorm2d(128),
#             nn.ReLU(inplace=False),  # 使用默认 ReLU 函数
#
#             nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False), # 128 -> 64
#             nn.BatchNorm2d(256),
#             nn.ReLU(inplace=False),  # 使用默认 ReLU 函数
#
#             nn.AdaptiveAvgPool2d((1, 1))  # 输出 (B, 1024, 1, 1)
#         )
#
#         # 水印编码器（输入 wm_bits 维，默认 8）
#         self.watermark_encoder = nn.Sequential(
#             nn.Linear(wm_bits, 64),
#             nn.ReLU(inplace=False),  # 使用默认 ReLU 函数
#             nn.Linear(64, 128),
#             nn.ReLU(inplace=False),  # 使用默认 ReLU 函数
#             nn.Linear(128, 256),
#             nn.ReLU(inplace=False),  # 使用默认 ReLU 函数
#         )
#
#         # 颜色扰动预测头：输入 (1024 图像特征 + 256 水印特征) -> 3*num_points
#         self.fc = nn.Sequential(
#             nn.Linear(256 + 256, 256),
#             nn.ReLU(inplace=False),  # 使用默认 ReLU 函数
#             nn.Linear(256, num_points*3)  # 输出 num_points 对 (dr, dg, db) -> 3 维扰动
#         )
#
#         # 归一化颜色扰动的最大偏移（即每个颜色通道的最大扰动，已在 [0,1] 范围内）
#         self.max_offset = max_pixel_offset  # 最大扰动的范围为 [0, 1]
#
#         self.num_points = num_points
#         self.wm_bits = wm_bits
#
#     def forward(self, image, watermark, orig_colors):
#         """
#         Args:
#             image: (B, 3, 256, 256)
#             watermark: (B, wm_bits)  默认 8
#             orig_colors: (B, num_points, 3)  默认 (B, 20, 3)，表示颜色参数，已归一化到 [0, 1]
#
#         Returns:
#             final_colors: (B, num_points, 3)  加扰动并裁剪到 [0, 1]
#         """
#         B = image.size(0)
#
#         # 图像特征
#         feat = self.encoder(image)     # (B, 1024, 1, 1)
#         img_feat = feat.view(B, -1)    # (B, 1024)
#
#         # 水印特征
#         wm_feat = self.watermark_encoder(watermark)  # (B, 256)
#
#         # 合并特征
#         combined = torch.cat([img_feat, wm_feat], dim=1)  # (B, 1280)
#
#         # 预测扰动，并限制到 [-max_offset, +max_offset]
#         delta = self.fc(combined).view(B, self.num_points, 3)  # (B, 80, 3)
#         delta = torch.tanh(delta) * self.max_offset
#         # 应用扰动并裁剪
#         final_colors = orig_colors + delta
#
#         final_colors = torch.clamp(final_colors, 0.0, 1.0)  # 限制在 [0, 1] 之间
#         return final_colors


class ColorWatermarkEncoder(nn.Module):
    def __init__(self, wm_bits=4, num_points=20):
        """
        Args:
            wm_bits: 水印比特数 (默认 8)
            num_points: 坐标点数量 (默认 80)
        """
        super(ColorWatermarkEncoder, self).__init__()

        # 水印编码器（输入 wm_bits 维，默认 8）
        self.watermark_encoder = nn.Sequential(
            nn.Linear(wm_bits, 64),
            nn.ReLU(inplace=False),  # 使用默认 ReLU 函数
            nn.Linear(64, 128),
            nn.ReLU(inplace=False),  # 使用默认 ReLU 函数
            nn.Linear(128, 256),
            nn.ReLU(inplace=False),  # 使用默认 ReLU 函数
        )

        # 颜色特征提取器：输入 (B, num_points, 3) 输出 (B, num_points * 3) 的特征
        self.color_encoder = nn.Sequential(
            nn.Linear(num_points * 3, 256),
            nn.ReLU(inplace=False),  # 使用默认 ReLU 函数
            nn.Linear(256, 256),
            nn.ReLU(inplace=False),  # 使用默认 ReLU 函数
        )

        # 颜色信息嵌入头：输入 256 水印特征和 256 颜色特征，输出嵌入水印后的颜色
        self.fc = nn.Sequential(
            nn.Linear(256 + 256, 256),  # 合并后的输入
            nn.ReLU(inplace=False),  # 使用默认 ReLU 函数
            nn.Linear(256, num_points * 3)  # 输出嵌入后的颜色 (B, num_points, 3)
        )

        self.num_points = num_points
        self.wm_bits = wm_bits

    def forward(self, watermark, orig_colors):
        """
        Args:
            watermark: (B, wm_bits) 默认 8
            orig_colors: (B, num_points, 3) 默认 (B, 20, 3)，表示颜色参数，已归一化到 [0, 1]

        Returns:
            final_colors: (B, num_points, 3) 嵌入水印后的颜色
        """
        B = watermark.size(0)

        # # 仅取 B 通道作为颜色输入：(B, num_points)
        # b_chan = orig_colors[:, :, 2]

        # 水印特征
        wm_feat = self.watermark_encoder(watermark)  # (B, 256)

        # 颜色特征提取
        color_feat = self.color_encoder(orig_colors.view(B, -1))  # (B, 256)

        # 合并水印特征与颜色特征
        combined = torch.cat([wm_feat, color_feat], dim=1)  # (B, 256 + 256)

        # # 嵌入水印到原始颜色信息
        # embedded_colors = self.fc(combined).view(B, self.num_points, 1)  # (B, num_points, 3)

        # 嵌入水印到原始颜色信息
        embedded_colors = self.fc(combined).view(B, self.num_points, 3)  # (B, num_points, 3)

        # out = orig_colors.clone()
        # out[:, :, 2] = embedded_colors  # 不做 in-place 到输入

        return embedded_colors


# 示例测试
if __name__ == "__main__":
    B = 2
    dummy_image = torch.rand(B, 3, 1024, 1024)  # 假设输入图像的像素范围是 [0, 1]
    watermark_bits = torch.randint(0, 2, (B, 8), dtype=torch.float32)  # 8 位水印
    orig_colors = torch.rand(B, 40, 3)  # 10 个点的颜色参数，已归一化到 [0, 1]

    model = ColorWatermarkEncoder(wm_bits=8, num_points=40)
    print(watermark_bits.shape)
    output_colors = model(watermark_bits, orig_colors)

    print("Original colors shape:", orig_colors)      # (B, 10, 3)
    print("Encoded colors shape:", output_colors)     # (B, 10, 3)
    print("Max |delta| (approx):", (output_colors - orig_colors).abs().max().item())  # 查看扰动最大值
