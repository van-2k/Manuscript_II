from torch.utils.data import Dataset, DataLoader
import os
import re
import cv2
import numpy as np
import torch
import xml.etree.ElementTree as ET

# ---------- 辅助函数 ----------
_FLOAT_RE = re.compile(r'^[\s]*([+-]?\d+(?:\.\d+)?)(?:[a-zA-Z%]+)?[\s]*$')

def _parse_float(s: str, default=None):
    if s is None:
        return default
    m = _FLOAT_RE.match(s)
    if not m:
        return default
    try:
        return float(m.group(1))
    except Exception:
        return default

def _style_to_dict(style_str: str):
    out = {}
    if not style_str:
        return out
    for pair in style_str.split(';'):
        if ':' in pair:
            k, v = pair.split(':', 1)
            out[k.strip().lower()] = v.strip()
    return out

def _get_attr_or_style(elem: ET.Element, key: str):
    # SVG 属性区分大小写，这里兼容 style 里的键名统一小写
    if key in elem.attrib:
        return elem.attrib.get(key)
    style_map = _style_to_dict(elem.attrib.get('style'))
    return style_map.get(key.lower())

def _is_black(val: str):
    if not val:
        return False
    v = val.strip().lower()
    if v == 'black':
        return True
    if v in ('#000', '#000000'):
        return True
    # rgb(0,0,0) / rgba(0,0,0,1)
    if v.startswith('rgb'):
        nums = re.findall(r'\d+(\.\d+)?', v)
        if len(nums) >= 3:
            r, g, b = [float(nums[0]), float(nums[1]), float(nums[2])]
            if r == 0 and g == 0 and b == 0:
                # 若有 alpha 也允许 1 或缺省
                return True
    return False

def _local_tag(elem: ET.Element):
    # 去掉命名空间前缀：{uri}rect -> rect
    return elem.tag.split('}')[-1] if isinstance(elem.tag, str) else elem.tag

# ---------- 数据集 ----------
class ImageDataIterator(Dataset):
    def __init__(self, image_folder):
        self.image_folder = image_folder
        self.image_files = sorted([f for f in os.listdir(image_folder) if f.lower().endswith('.png')])
        self.svg_files = [re.sub(r'\.png$', '.svg', f, flags=re.IGNORECASE) for f in self.image_files]

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_file = self.image_files[idx]
        svg_file = self.svg_files[idx]

        img_path = os.path.join(self.image_folder, img_file)
        svg_path = os.path.join(self.image_folder, svg_file)

        # 读取图像 -> [C,H,W] 的 float32 张量
        image = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Cannot read image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        image = np.transpose(image, (2, 0, 1))
        image_tensor = torch.from_numpy(image)

        # 解析 SVG，仅提取 2x2 且 fill 为任意颜色的 <rect> 的 (x,y)
        try:
            tree = ET.parse(svg_path)
            root = tree.getroot()
        except Exception as e:
            # 解析失败时返回一个占位点
            tensor_input = torch.tensor([[0.0, 0.0]], dtype=torch.float32)
            color_input = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32)  # 占位颜色
            data_mark = torch.tensor([0], dtype=torch.float32)  # 占位 data-mark
        else:
            coords = []
            colors = []  # 用于保存每个矩形的颜色
            data_marks = []  # 用于保存 data-mark

            for el in root.iter():
                if _local_tag(el) != 'rect':
                    continue

                # 宽高（支持属性或 style）
                w = _parse_float(_get_attr_or_style(el, 'width'))
                h = _parse_float(_get_attr_or_style(el, 'height'))

                # 必须严格 0.1×1.171875 或 1.171875×0.1 的矩形
                if (w != 0.1 or h != 1.171875) and (w != 1.171875 or h != 0.1):
                    continue

                # 颜色（不再限制为黑色）
                fill = _get_attr_or_style(el, 'fill')
                if not fill:  # 如果没有颜色，则跳过
                    continue

                # 位置
                x = _parse_float(_get_attr_or_style(el, 'x'), 0.0)
                y = _parse_float(_get_attr_or_style(el, 'y'), 0.0)
                coords.append([x, y])
                colors.append(fill)  # 存储颜色



            # 提取最多 10 个符合条件的矩形
            if len(coords) == 0:
                tensor_input = torch.tensor([[0.0, 0.0]], dtype=torch.float32)
                color_input = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32)  # 占位颜色

            else:
                coords_sorted = coords[:80]
                color_sorted = colors[:80]  # 对应的颜色也最多取 10 个


                tensor_input = torch.tensor(coords_sorted, dtype=torch.float32)

                # 将颜色转换为 RGB 格式，如果是颜色代码则解析
                color_input = torch.zeros((len(color_sorted), 3), dtype=torch.float32)  # 初始化 RGB 张量
                for i, color in enumerate(color_sorted):
                    color_input[i] = self._parse_color_to_rgb255(color)


        # 其他返回保持你原来的结构
        binary_code = torch.tensor(np.random.choice([0, 1], (1, 8)), dtype=torch.float32)
        file_name = os.path.splitext(img_file)[0]

        return image_tensor, binary_code, file_name, tensor_input, color_input

    def _parse_color_to_rgb255(self, color: str) -> torch.Tensor:
        """ 将颜色字符串转换为 RGB (0-1 范围) 格式 """
        color = color.strip().lower()
        if color.startswith('rgb'):
            nums = re.findall(r'[\d.]+', color)
            if len(nums) == 3:
                r, g, b = [float(num) / 255 for num in nums]
                return torch.tensor([r, g, b], dtype=torch.float32)
        if color.startswith('#'):
            hex_color = color[1:]
            if len(hex_color) == 3:
                r, g, b = [int(hex_color[i] * 2, 16) for i in range(3)]
            elif len(hex_color) == 6:
                r, g, b = [int(hex_color[i:i+2], 16) for i in range(0, 6, 2)]
            return torch.tensor([r / 255.0, g / 255.0, b / 255.0], dtype=torch.float32)
        return torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32)  # 默认返回黑色


if __name__ == "__main__":

    folder = "/home/zhutangguo/PycharmProjects/svg_research/diffvg/SVG_rect_1*3/SVG_rect_1*3_320_40"
    # dataset = ImageDataset(folder)
    # dataloader = DataLoader(dataset, batch_size=1, shuffle=True)

    dataset = ImageDataIterator(folder)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True, drop_last=True)


    for data in dataloader:
        image_tensor, binary_code, file_name, tensor_input, color_input = data
        print( tensor_input.shape, color_input)