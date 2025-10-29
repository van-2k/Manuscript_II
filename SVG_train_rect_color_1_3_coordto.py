import os

# import pydiffvg
import torch
import torch.nn as nn
import torch.nn.functional as F
# from pydiffvg import Rect, Circle, Path
from torchvision.utils import save_image
from torch.utils.data import DataLoader
from Noise_pipeline import apply_noise


# 定义网络参数
from SVG_decoder_resnet18 import WatermarkDecoder
from SVG_encoder_color_b import ColorWatermarkEncoder


from SVG_dataloader_id import ImageDataIterator

class RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.round(x)
    @staticmethod
    def backward(ctx, g):
        return g  # 直通

def svg_coords_to_png_int(
    coords: torch.Tensor,                 # [B, NUM, 2], SVG用户坐标
    viewbox: tuple,                       # (minx, miny, vw, vh)
    out_w: int, out_h: int,               # 输出PNG大小（像素）
    preserve_aspect_ratio: str = "xMidYMid meet"  # 或 "none"
) -> torch.Tensor:
    """
    将 SVG 坐标映射到 PNG 像素坐标 (整数)，仿 CairoSVG 行为。
    返回: [B, NUM, 2] 的 long 张量，(px, py)
    """
    assert coords.dim() == 3 and coords.size(-1) == 2, "coords must be [B, NUM, 2]"
    minx, miny, vw, vh = map(float, viewbox)
    device = coords.device

    x = coords[..., 0].to(torch.float32)
    y = coords[..., 1].to(torch.float32)

    vw_t = torch.tensor(vw,  dtype=torch.float32, device=device)
    vh_t = torch.tensor(vh,  dtype=torch.float32, device=device)
    minx_t = torch.tensor(minx, dtype=torch.float32, device=device)
    miny_t = torch.tensor(miny, dtype=torch.float32, device=device)
    outw_t = torch.tensor(float(out_w), dtype=torch.float32, device=device)
    outh_t = torch.tensor(float(out_h), dtype=torch.float32, device=device)

    if preserve_aspect_ratio.lower() == "none":
        # 非等比：分别缩放
        sx = outw_t / vw_t
        sy = outh_t / vh_t
        px = (x - minx_t) * sx
        py = (y - miny_t) * sy
    else:
        # 等比缩放 + 居中
        sx = outw_t / vw_t
        sy = outh_t / vh_t
        s  = torch.minimum(sx, sy)
        tx = (outw_t - s * vw_t) * 0.5 - s * minx_t
        ty = (outh_t - s * vh_t) * 0.5 - s * miny_t
        px = s * x + tx
        py = s * y + ty

    # 四舍五入到最近像素，并裁剪到合法范围
    px = torch.clamp(torch.round(px), 0, out_w - 1).long()
    py = torch.clamp(torch.round(py), 0, out_h - 1).long()

    out = torch.stack([px, py], dim=-1)
    return out

class PixelwiseMSELoss(nn.Module):
    def __init__(self):
        super(PixelwiseMSELoss, self).__init__()

    def forward(self, predicted_colors, color_input):
        """
        计算每个像素的均方误差，使得每个像素的颜色值与目标接近。
        """
        # 计算每个像素的 MSE，强迫每个像素通道一致
        loss = (predicted_colors - color_input) ** 2
        return loss.mean()


class PixelwiseMSELoss_2(nn.Module):
    def __init__(self):
        super(PixelwiseMSELoss_2, self).__init__()

    def forward(self, predicted_colors, color_input):
        """
        计算每个像素的均方误差，但关注最大差异而不是平均差异
        """
        # 计算每个像素每个通道的 MSE
        pixelwise_loss = (predicted_colors - color_input) ** 2

        # 找到所有像素所有通道中最大的误差值
        max_loss = pixelwise_loss.max()

        return max_loss




import torch

def render_rectangles(images: torch.Tensor, coords: torch.Tensor, colors: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    """
    在批量图像上绘制多个 1x5 矩形，并根据颜色参数为每个矩形赋予不同的颜色。

    Args:
        images (Tensor): (B, C, H, W) 输入图像，值域 [0, 1]
        coords (Tensor): (B, num, 2) 每张图像的多个矩形的左上角坐标 (x, y)
        colors (Tensor): (B, num, 3) 每个矩形的颜色，RGB 格式
        sigma (float): 控制矩形边缘柔和程度

    Returns:
        Tensor: (B, C, H, W) 输出图像，矩形绘制在原图上
    """
    B, C, H, W = images.shape
    num = coords.shape[1]  # 每张图像中的矩形数量
    device = images.device

    # 构造网格 (1, H, W)
    ys = torch.arange(H, device=device).view(1, H, 1).expand(1, H, W)
    xs = torch.arange(W, device=device).view(1, 1, W).expand(1, H, W)

    # 初始化输出图像，最初为原图
    output = images.clone()

    # 循环绘制每个矩形
    for i in range(num):  # 每张图的多个坐标
        x0 = coords[:, i, 0].view(B, 1, 1)  # 矩形左上角 x 坐标
        y0 = coords[:, i, 1].view(B, 1, 1)  # 矩形左上角 y 坐标

        # 计算平滑的矩形边缘
        # 1x5 矩形：宽度为 1，高度为 5
        x_in = torch.sigmoid((xs - x0 + 0.5) * (10.0 / sigma)) * (
                1 - torch.sigmoid((xs - (x0 + 1) + 0.5) * (10.0 / sigma)))
        y_in = torch.sigmoid((ys - y0 + 0.5) * (10.0 / sigma)) * (
                1 - torch.sigmoid((ys - (y0 + 6) + 0.5) * (10.0 / sigma)))  # 高度为 5

        rect_mask = x_in * y_in  # (B, H, W)

        # 获取当前矩形的颜色
        current_color = colors[:, i].view(B, 1, 1, 3)  # (B, 1, 1, 3)
        current_color = current_color.expand(-1, H, W, -1)  # (B, H, W, 3)
        current_color = current_color.permute(0, 3, 1, 2)  # (B, 3, H, W) 交换通道位置

        # 合成图像
        mask = rect_mask.unsqueeze(1)  # (B, 1, H, W)
        output = output * (1 - mask) + current_color * mask  # 合成图像

    return output





# 定义模型
# encoder = ColorWatermarkEncoder( wm_bits=8, num_points=40,  max_pixel_offset=0.03)
encoder = ColorWatermarkEncoder( wm_bits=8, num_points=60)
decoder = WatermarkDecoder()


def init_weights(m):
    if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)

encoder.apply(init_weights)




# 将网络移至 GPU（如果可用）
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
encoder.to(device)
decoder.to(device)


# optimizer = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=0.00005)
optimizer = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=0.00001)

# mse_loss1 = MaskPatchDifferenceLoss()
mse_loss2 = nn.BCEWithLogitsLoss()

# mse_loss2 = nn.MSELoss()
mse_loss3 = PixelwiseMSELoss()
mse_loss3_2 = PixelwiseMSELoss_2()





# 设置训练参数
num_epochs = 400
save_path = '/media/penglab/datac/wantianhang/Project/SVG_project/Manuscript_II/save_pth'  # 指定保存权重的文件夹
iteration_print_interval = 10

folder = "/media/penglab/datac/wantianhang/Project/SVG_project/Manuscript_II/result/output_251027"
# dataset = ImageDataset(folder)
# dataloader = DataLoader(dataset, batch_size=1, shuffle=True)

dataset = ImageDataIterator(folder)
dataloader = DataLoader(dataset, batch_size=6, shuffle=True, drop_last=True)


# <class 'pydiffvg.shape.Rect'>
# <class 'pydiffvg.shape.Circle'>
# <class 'pydiffvg.shape.Path'>

# 开始训练
for epoch in range(1, num_epochs + 1):
    encoder.train()
    decoder.train()
    epoch_loss = 0.0

    for i, (image_tensor, binary_code, file_name, tensor_input, color_input) in enumerate(dataloader):
        # 将数据移至 GPU（如果可用）


        input_image = image_tensor.to(device)
        color_input = color_input.to(device)


        input_tensor = tensor_input .to(device)


        target_watermark = binary_code.to(device)

        target_watermark = torch.squeeze(target_watermark, dim=1)




        # 重置梯度
        optimizer.zero_grad()
        # print(input_image.shape, target_watermark.shape, input_tensor.shape)

        # 前向传播
        predicted_colors = encoder(target_watermark, color_input)

        # 计算损失（仅计算非填充部分）

        colors = predicted_colors




        colors_index = torch.squeeze(colors, dim=0)




        coords_index = svg_coords_to_png_int(input_tensor, (0, 0, 100, 100), 1024, 1024)

        # coords_index = input_tensor * 512.




        embedded_image = render_rectangles(input_image, coords_index, colors_index)

        out = apply_noise(
            embedded_image,  # torch.Tensor: [N, C, H, W]
            device=device,  # 或 "cpu"
            noise_specs=[
                "Jpeg(16, 6, 6)", "Jpeg(20, 7, 7)", "Jpeg(25, 9, 9)", "Gaussian_noise(0.0,0.15)",
                "Gaussian_noise(0.0,0.15)",
                "dropout(0.5,0.5)", "cropout((0.7,0.7),(0.7,0.7))", "gaussian(5,1.5)"
            ],
            add_identity=True  # 训练时若想加入无噪声选项可设为 True
        )

        # 遍历每个样本保存
        for img_tensor, name in zip(out, file_name):  # file_name 是长度为 B 的 list
            save_path_2 = os.path.join("/media/penglab/datac/wantianhang/Project/SVG_project/Manuscript_II/save_pth/view", name + ".png")
            save_image(img_tensor, save_path_2)



        extracted_watermark = decoder(out)



        # print(coords_index_round)

        # image_loss  = MaskPatchDifferenceLoss(input_image, coords_index)
        # image_loss = 1 - ssim(embedded_image, input_image, data_range=1.0, size_average=True)

        # coord_loss = mse_loss3(coords_index, input_tensor / 120.)

        color_loss1 = mse_loss3(predicted_colors, color_input)
        color_loss2 = mse_loss3_2(predicted_colors, color_input)



        extraction_loss = mse_loss2(extracted_watermark, target_watermark)  # 提取水印精度损失

        # total_loss = 0.2 * extraction_loss + 0.4 * image_loss + 0.4 * coord_loss
        # total_loss = 0.6 * extraction_loss + 0.4 * image_loss
        # total_loss = extraction_loss

        total_loss = 0.2 * extraction_loss + 0.2 * color_loss1 + 0.6 * color_loss2
        # 反向传播和优化
        total_loss.backward()
        optimizer.step()

        epoch_loss += total_loss.item()

        # 打印分开的损失信息
        if (i + 1) % iteration_print_interval == 0:
            # print(extracted_watermark, target_watermark, min, max)
            print(f'Epoch [{epoch}/{num_epochs}], Iteration [{i + 1}/{8000}]')
            print(f'  Extraction Loss: {extraction_loss.item():.4f}')
            print(f'  color_loss1: {color_loss1.item():.4f}')
            print(f'  color_loss2: {color_loss2.item():.4f}')


            print(f'  Total Loss: {total_loss.item():.4f}')

        # 每 5 个 epoch 保存权重
    if epoch % 20 == 0:
        encoder_path = save_path + f'encoder_epoch_{epoch}.pth'
        decoder_path = save_path + f'decoder_epoch_{epoch}.pth'
        torch.save(encoder.state_dict(), encoder_path)
        torch.save(decoder.state_dict(), decoder_path)
        print(f'Models saved at epoch {epoch}')

        # 打印每个 epoch 的平均损失
    print(f'Epoch [{epoch}/{num_epochs}] Average Loss: {epoch_loss / 2000:.4f}')

    print("Training complete.")

